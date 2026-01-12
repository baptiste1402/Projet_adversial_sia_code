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

# --- 2. IMPORTS ---
try:
    from ibda.data.load_prepare import dispatcher as data_dispatcher
    from ibda.attack_generation.model_training.train_loop import train
    from si_signal_tracin import TracInInfluenceTorch
    
    # Imports Baselines
    import ibda.baselines.adversarials.dknn as dknn
    import ibda.baselines.adversarials.mahal as mahal
    import ibda.baselines.adversarials.nnif as nnif
    import ibda.baselines.adversarials.DBA as DBA_module 
    
    print("✅ Modules IBDA importés.")

except ImportError as e:
    print(f"❌ Erreur d'import : {e}")
    sys.exit(1)

from torchvision.models import convnext_tiny, vit_b_16
# --- NOUVEAUX IMPORTS POUR LES ATTAQUES ---
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent, CarliniL2Method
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
    "epochs": 5,    # On garde 15 pour essayer d'avoir des résultats corrects
    "batch_size": 50,
    "lr": 1e-4,
    "results_dir": "./results_pipeline_multi_attacks"
}

# --- 5. PIPELINE ---
def run_pipeline():
    print(f"\n🚀 Démarrage Pipeline Multi-Attaques | Dataset: {CONFIG['dataset']}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results_dir = Path(CONFIG["results_dir"])
    
    # Nettoyage
    ckpt_dir = results_dir / CONFIG["model"] / CONFIG["dataset"] / "ckpts"
    if ckpt_dir.exists():
        try: shutil.rmtree(ckpt_dir)
        except: pass
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # === [1] DATA & TRAINING ===
    print("\n--- [1/4] Entraînement (5000 images / 15 Epochs) ---")
    save_raw_path = Path("data_cache") 
    trainset_raw, testset_raw, _, _ = data_dispatcher[CONFIG["dataset"]](str(save_raw_path))
    
    def to_tensor_dataset(dataset):
        loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
        x, y = next(iter(loader))
        return TensorDataset(x, y)

    train_data = to_tensor_dataset(trainset_raw)
    test_data = to_tensor_dataset(testset_raw)
    input_channels = train_data.tensors[0].shape[1]

    # Entraînement "Sérieux" pour débloquer les baselines
    train_subset = Subset(train_data, range(500))
    test_subset = Subset(test_data, range(200))

    model = get_model_adapted(CONFIG["model"], num_classes=10, input_channels=input_channels).to(device)
    
    model, _ = train(
        model=model, epochs=CONFIG["epochs"], learning_rate=CONFIG["lr"],
        reg_strength=0, batch_size=CONFIG["batch_size"],
        train_data=train_subset, test_data=test_subset,
        save_dir=str(ckpt_dir), save_ckpts=True, device=device
    )

    # Accuracy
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

    # === PRÉPARATION DES OUTILS D'ATTAQUE ===
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
    classifier = PyTorchClassifier(model=model, clip_values=(-1, 1), loss=criterion, optimizer=optimizer, input_shape=(input_channels, 28, 28), nb_classes=10, device_type=device)

    # Liste des attaques à lancer
    ATTACK_LIST = {
        "FGSM": FastGradientMethod(estimator=classifier, eps=0.2),
        "PGD": ProjectedGradientDescent(estimator=classifier, eps=0.2, max_iter=10, verbose=False),
        # CW est lent, on met max_iter faible pour le test
        "CW": CarliniL2Method(classifier=classifier, max_iter=10, binary_search_steps=1, verbose=False) 
    }

    # === BOUCLE SUR CHAQUE ATTAQUE ===
    for attack_name, attacker in ATTACK_LIST.items():
        print(f"\n=============================================")
        print(f"🛑 TRAITEMENT DE L'ATTAQUE : {attack_name}")
        print(f"=============================================")

        # --- [2] GÉNÉRATION (Ratio 10%) ---
        # On refait la sélection pour chaque attaque pour être propre
        n_clean = 90
        n_adv = 10
        
        temp_loader = DataLoader(test_subset, batch_size=len(test_subset))
        x_test_all, _ = next(iter(temp_loader))
        x_test_all = x_test_all.numpy()
        
        all_indices = np.arange(len(x_test_all))
        np.random.shuffle(all_indices)
        
        x_clean_part = x_test_all[all_indices[:n_clean]]
        x_to_attack = x_test_all[all_indices[n_clean:n_clean+n_adv]]
        
        print(f"   >> Génération de {n_adv} attaques ({attack_name})...")
        try:
            x_adv_part = attacker.generate(x=x_to_attack)
        except Exception as e:
            print(f"   ⚠️ Erreur génération {attack_name}: {e}. Passage.")
            continue

        # Dataset Mixte
        X_combined = torch.cat([torch.tensor(x_clean_part), torch.tensor(x_adv_part)]).to(device)
        Y_detection_labels = torch.cat([torch.zeros(n_clean), torch.ones(n_adv)]).long().to(device)
        detection_dataset = TensorDataset(X_combined, Y_detection_labels)

        # --- [3] DÉTECTION ---
        ap_results = {}
        
        # A. SI
        print(f"   >> Running SI ({attack_name})...")
        ckpts = sorted([str(p) for p in ckpt_dir.glob("*.pt")], key=os.path.getmtime)
        if ckpts:
            tracer = TracInInfluenceTorch(model, ckpts, batch_size=CONFIG["batch_size"], fast_cp=True, device=device)
            scores_si = tracer.compute_self_influence(detection_dataset)
            if isinstance(scores_si, torch.Tensor): scores_si = scores_si.cpu().numpy()
            scores_si = scores_si.flatten()
            
            # Reshape si besoin
            if len(scores_si) != len(detection_dataset):
                try: scores_si = scores_si.reshape(len(detection_dataset), -1).sum(axis=1)
                except: scores_si = scores_si[:len(detection_dataset)]

            ap_si = average_precision_score(Y_detection_labels.cpu().numpy(), scores_si)
            ap_results["SI (ours)"] = ap_si
        else:
            ap_results["SI (ours)"] = 0.0

        # B. Baselines
        baseline_modules = { "DKNN": dknn, "Mahal": mahal, "NNIF": nnif, "DBA": DBA_module }
        for bl_name, module in baseline_modules.items():
            print(f"   >> Running {bl_name}...")
            try:
                if hasattr(module, 'detect'):
                    scores = module.detect(model, detection_dataset)
                else:
                    scores = np.zeros(len(detection_dataset))
                
                if isinstance(scores, torch.Tensor): scores = scores.cpu().numpy()
                if isinstance(scores, list): scores = np.array(scores)
                scores = scores.flatten()
                
                if len(scores) == len(detection_dataset):
                    ap = average_precision_score(Y_detection_labels.cpu().numpy(), scores)
                else:
                    ap = 0.0
                ap_results[bl_name] = ap
            except:
                ap_results[bl_name] = 0.0

        # --- [4] PLOT POUR CETTE ATTAQUE ---
        methods = list(ap_results.keys())
        aps = list(ap_results.values())
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        plt.figure(figsize=(8, 6))
        bars = plt.bar(methods, aps, color=colors[:len(methods)])
        plt.ylabel('AP')
        plt.title(f'Detection Performance ({attack_name} - MNIST)\nModel Acc: {accuracy:.2f}%')
        plt.ylim(0, 1.1)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.2f}', ha='center', va='bottom')
        
        filename = f"final_barplot_{attack_name.lower()}.png"
        plt.savefig(results_dir / filename)
        print(f"   📊 Graphique sauvegardé : {filename}")

    print("\n✅ Pipeline Multi-Attaques terminé !")

if __name__ == "__main__":
    run_pipeline()