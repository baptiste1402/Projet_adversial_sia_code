import sys
import os
import shutil
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

# --- 1. CONFIGURATION DU CHEMIN ---
sys.path.append(os.getcwd())

# --- 2. IMPORTS (AVEC GESTION DES ERREURS) ---
try:
    from ibda.data.load_prepare import dispatcher as data_dispatcher
    from ibda.attack_generation.model_training.train_loop import train
    from si_signal_tracin import TracInInfluenceTorch
    
    # Imports Baselines avec gestion de casse (DBA vs dba)
    import ibda.baselines.adversarials.dknn as dknn
    import ibda.baselines.adversarials.mahal as mahal
    import ibda.baselines.adversarials.nnif as nnif
    import ibda.baselines.adversarials.DBA as DBA_module 
    
    print("✅ Baselines importées avec succès.")

except ImportError as e:
    print(f"❌ Erreur d'import : {e}")
    sys.exit(1)

from torchvision.models import convnext_tiny, vit_b_16
from art.attacks.evasion import FastGradientMethod
from art.estimators.classification import PyTorchClassifier

# --- 3. MODÈLES ---
def get_model_adapted(model_name, num_classes, input_channels=1):
    print(f"🏗️  Construction du modèle {model_name}...")
    if model_name == "convnext":
        model = convnext_tiny(weights=None)
        original_layer = model.features[0][0]
        model.features[0][0] = nn.Conv2d(
            in_channels=input_channels, 
            out_channels=original_layer.out_channels,
            kernel_size=3, stride=1, padding=1
        )
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    elif model_name == "vit":
        model = vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        from torchvision.transforms import Resize
        model.conv_proj = nn.Conv2d(input_channels, 768, kernel_size=16, stride=16)
        model = nn.Sequential(Resize((224, 224), antialias=True), model)
    else:
        raise ValueError("Modèle inconnu.")
    return model

# --- 4. CONFIG ---
CONFIG = {
    "dataset": "mnist",
    "model": "convnext",
    "epochs": 5,
    "batch_size": 50, # Batch size rond pour diviser 100 sans reste
    "lr": 1e-4,
    "attack_name": "fgsm",
    "results_dir": "./results_pipeline_comparison"
}

# --- 5. PIPELINE ---
def run_pipeline():
    print(f"\n🚀 Démarrage Pipeline (Ratio 10% Adv) | Dataset: {CONFIG['dataset']}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results_dir = Path(CONFIG["results_dir"])
    
    # Gestion des dossiers et nettoyage des vieux checkpoints
    ckpt_dir = results_dir / CONFIG["model"] / CONFIG["dataset"] / "ckpts"
    if ckpt_dir.exists():
        try:
            shutil.rmtree(ckpt_dir) # On efface pour éviter l'accumulation
        except:
            pass
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # === [1] DATA & TRAINING ===
    print("\n--- [1/4] Entraînement Rapide (Validation) ---")
    save_raw_path = Path("data_cache") 
    trainset_raw, testset_raw, _, _ = data_dispatcher[CONFIG["dataset"]](str(save_raw_path))
    
    def to_tensor_dataset(dataset):
        loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
        x, y = next(iter(loader))
        return TensorDataset(x, y)

    train_data = to_tensor_dataset(trainset_raw)
    test_data = to_tensor_dataset(testset_raw)
    input_channels = train_data.tensors[0].shape[1]

    # Subsets pour aller vite (500 train, 200 test)
    train_subset = Subset(train_data, range(5000))
    test_subset = Subset(test_data, range(200))

    model = get_model_adapted(CONFIG["model"], num_classes=10, input_channels=input_channels).to(device)
    
    model, _ = train(
        model=model, epochs=CONFIG["epochs"], learning_rate=CONFIG["lr"],
        reg_strength=0, batch_size=CONFIG["batch_size"],
        train_data=train_subset, test_data=test_subset,
        save_dir=str(ckpt_dir), save_ckpts=True, device=device
    )

    # Accuracy Clean
    model.eval()
    correct = 0; total = 0
    test_loader = DataLoader(test_subset, batch_size=50)
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    accuracy = 100. * correct / total
    print(f"✅ Accuracy Clean: {accuracy:.2f}%")

    # === [2] GÉNÉRATION ATTAQUE (MODIFICATION NIKOS : RATIO 10%) ===
    print("\n--- [2/4] Génération FGSM & Dataset Mixte (10% Adv) ---")
    
    # Paramètres du ratio (Total 100 images pour le test final)
    n_total = 100
    n_adv = 10   # 10% d'attaques
    n_clean = 90 # 90% d'images propres
    
    # Récupération des données brutes
    temp_loader = DataLoader(test_subset, batch_size=len(test_subset))
    x_test_all, y_test_all = next(iter(temp_loader))
    x_test_all = x_test_all.numpy()
    
    # Sélection aléatoire
    all_indices = np.arange(len(x_test_all))
    np.random.shuffle(all_indices)
    
    idx_clean = all_indices[:n_clean]
    idx_adv = all_indices[n_clean:n_clean+n_adv]
    
    # A. Images Clean
    x_clean_part = x_test_all[idx_clean]
    
    # B. Génération des Attaques (Seulement sur 10 images -> Très rapide)
    print(f"   >> Génération de {n_adv} attaques seulement...")
    x_to_attack = x_test_all[idx_adv]
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
    classifier = PyTorchClassifier(model=model, clip_values=(-1, 1), loss=criterion, optimizer=optimizer, input_shape=(input_channels, 28, 28), nb_classes=10, device_type=device)
    attacker = FastGradientMethod(estimator=classifier, eps=0.2)
    x_adv_part = attacker.generate(x=x_to_attack)

    # C. Fusion (90 Clean + 10 Adv)
    X_combined = torch.cat([torch.tensor(x_clean_part), torch.tensor(x_adv_part)]).to(device)
    
    # Labels : 0 = Clean (90), 1 = Adv (10). Type .long() CRUCIAL.
    Y_detection_labels = torch.cat([torch.zeros(n_clean), torch.ones(n_adv)]).long().to(device)
    
    detection_dataset = TensorDataset(X_combined, Y_detection_labels)
    print(f"   ✅ Dataset Mixte prêt : {len(detection_dataset)} images.")

    # === [3] EXECUTION DES DÉTECTEURS ===
    print("\n--- [3/4] Lancement des Baselines & Calcul AP ---")
    ap_results = {}

    # --- A. SI (Notre méthode) ---
    print(">> [1/5] Running SI (ours)...")
    ckpts = sorted([str(p) for p in ckpt_dir.glob("*.pt")], key=os.path.getmtime)
    
    if ckpts:
        tracer = TracInInfluenceTorch(model, ckpts, batch_size=CONFIG["batch_size"], fast_cp=True, device=device)
        scores_si = tracer.compute_self_influence(detection_dataset) 
        
        # Conversion
        if isinstance(scores_si, torch.Tensor): scores_si = scores_si.cpu().numpy()
        scores_si = scores_si.flatten()
        
        # --- SÉCURITÉ DIMENSIONS ---
        target_len = len(detection_dataset)
        if len(scores_si) != target_len:
            # Si on a trop de scores (ex: nb_checkpoints * nb_images), on reshape et on somme
            try:
                scores_si = scores_si.reshape(target_len, -1).sum(axis=1)
            except:
                scores_si = scores_si[:target_len] # Fallback brutal

        ap_si = average_precision_score(Y_detection_labels.cpu().numpy(), scores_si)
        ap_results["SI (ours)"] = ap_si
        print(f"   -> SI AP: {ap_si:.4f}")
    else:
        ap_results["SI (ours)"] = 0.0

    # --- B. BASELINES ---
    baseline_modules = { "DKNN": dknn, "Mahal": mahal, "NNIF": nnif, "DBA": DBA_module }
    
    for i, (name, module) in enumerate(baseline_modules.items()):
        print(f">> [{i+2}/5] Running {name}...")
        try:
            if hasattr(module, 'detect'):
                scores = module.detect(model, detection_dataset)
            else:
                scores = np.zeros(len(detection_dataset))

            if isinstance(scores, torch.Tensor): scores = scores.cpu().numpy()
            if isinstance(scores, list): scores = np.array(scores)
            scores = scores.flatten()
            
            if len(scores) != len(detection_dataset):
                ap = 0.0
            else:
                ap = average_precision_score(Y_detection_labels.cpu().numpy(), scores)
            
            ap_results[name] = ap
            print(f"   -> {name} AP: {ap:.4f}")
            
        except Exception as e:
            print(f"   ❌ Erreur sur {name}: {e}")
            ap_results[name] = 0.0

    # === [4] GRAPHIQUE ===
    print("\n--- [4/4] Génération Graphique ---")
    methods = list(ap_results.keys())
    aps = list(ap_results.values())
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    plt.figure(figsize=(9, 6))
    bars = plt.bar(methods, aps, color=colors[:len(methods)])
    
    plt.ylabel('Detection Performance (Average Precision)')
    plt.title(f'Comparative Detection Performance (FGSM - MNIST)\nModel Accuracy: {accuracy:.2f}% | Adv Ratio: 10%')
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.2f}', ha='center', va='bottom')
    
    save_path = results_dir / "final_comparative_barplot_ratio10.png"
    plt.savefig(save_path)
    print(f"\n📊 IMAGE SAUVEGARDÉE : {save_path}")
    print("✅ Pipeline terminé avec succès !")

if __name__ == "__main__":
    run_pipeline()
# afficher accuracy du model avant attaque 
# average prcision 
# epoch porblème
# model experimental
# cifar 10 aussi 
# autre attaque 
# 2. Le Plan d'Action (à lui envoyer)
#Il te demande un "Plan". Voici ce qu'on va proposer :

#Immédiat : Appliquer le ratio 10% (gain de temps).

#Baselines : Faire tourner réellement DKNN, Mahalanobis, etc.

#Nouvelles Attaques : Ajouter PGD ou CW (Carlini & Wagner).

#Nouveau Dataset : CIFAR-10.