"""ResNet-50 based encoder that outputs an embedding vector per image."""
from typing import Optional
import torch
import torch.nn as nn
import torchvision.models as models


class ResNetEncoder(nn.Module):
    def __init__(self, embed_dim: int = 512, trainable: bool = False):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        # Remove the final fully connected layer and avgpool
        modules = list(resnet.children())[:-2]
        self.backbone = nn.Sequential(*modules)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        feat_dim = resnet.fc.in_features
        self.fc = nn.Linear(feat_dim, embed_dim)
        self.bn = nn.LayerNorm(embed_dim)

        if not trainable:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to embedding vectors.

        Args:
            images: tensor of shape (B, C, H, W)

        Returns:
            embeddings: tensor of shape (B, embed_dim)
        """
        feats = self.backbone(images)  # (B, C', H', W')
        pooled = self.avgpool(feats).flatten(1)  # (B, feat_dim)
        emb = self.fc(pooled)  # (B, embed_dim)
        emb = self.bn(emb)
        return emb


if __name__ == "__main__":
    m = ResNetEncoder(embed_dim=512)
    x = torch.randn(2, 3, 224, 224)
    y = m(x)
    print(y.shape)
