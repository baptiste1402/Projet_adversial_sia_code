import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, vit_b_16, ConvNeXt_Tiny_Weights, ViT_B_16_Weights

def get_convnext(num_classes, input_shape):
    # ConvNeXt attend des images en 3 canaux (RGB). 
    # MNIST/FMNIST sont en noir et blanc (1 canal), il faudra adapter.
    weights = ConvNeXt_Tiny_Weights.DEFAULT
    model = convnext_tiny(weights=weights)
    
    # On adapte la dernière couche pour ton nombre de classes (10 pour MNIST/CIFAR)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    
    # Si l'image est en noir et blanc (1 channel), on adapte la première couche
    if input_shape[0] == 1:
        old_layer = model.features[0][0]
        new_layer = nn.Conv2d(1, old_layer.out_channels, 
                              kernel_size=old_layer.kernel_size, 
                              stride=old_layer.stride, 
                              padding=old_layer.padding)
        model.features[0][0] = new_layer
        
    return model

def get_vit(num_classes, input_shape):
    # ViT attend obligatoirement du 224x224 généralement, il faudra redimensionner tes images
    # ou utiliser un ViT modifié. Pour l'instant, utilisons la version standard.
    weights = ViT_B_16_Weights.DEFAULT
    model = vit_b_16(weights=weights)
    
    # Adaptation de la tête de classification
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    
    # Adaptation pour le noir et blanc si besoin
    if input_shape[0] == 1:
        old_layer = model.conv_proj
        new_layer = nn.Conv2d(1, old_layer.out_channels, 
                              kernel_size=old_layer.kernel_size, 
                              stride=old_layer.stride, 
                              padding=old_layer.padding)
        model.conv_proj = new_layer
        
    return model

# Le fameux "Dispatcher" que le code cherchait
dispatcher = {
    "convnext": get_convnext,
    "vit": get_vit
}