"""
FASE 2 — Arquitetura U-Net clássica para segmentação semântica multi-classe.

Justificativa da escolha
------------------------
A U-Net (Ronneberger et al., 2015) é o baseline canônico para segmentação densa
em datasets pequenos/médios: as *skip connections* entre encoder e decoder
recombinam detalhes espaciais de alta frequência — exatamente o que se perde no
gargalo convolucional e o que caracteriza texturas de corrosão (pitting,
descamação). A cabeça de saída possui um canal por classe, resolvendo
simultaneamente detecção (máscara) e classificação de severidade (canal ativo).

Alternativas documentadas no README: DeepLabV3+, YOLOv8-seg, Mask2Former.

Restrição geométrica: entrada deve ter dimensões múltiplas de 16
(quatro reduções espaciais de fator 2).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """[Conv3x3 -> BN -> ReLU] x2 — bloco convolucional básico da U-Net."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.bloco = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bloco(x)


class Down(nn.Module):
    """Redução espacial 2x seguida de DoubleConv (lado do encoder)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.etapa = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.etapa(x)


class Up(nn.Module):
    """
    Expansão espacial 2x (ConvTranspose) + concatenação com skip + DoubleConv.

    Após a transposição, os canais caem pela metade; a concatenação com a skip
    connection do mesmo nível restaura `in_channels` antes da convolução.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x_expanso: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x_expanso = self.up(x_expanso)
        dh = x_skip.size(2) - x_expanso.size(2)
        dw = x_skip.size(3) - x_expanso.size(3)
        # Padding assimétrico para tolerar entradas não múltiplas exatas de 16
        x_expanso = F.pad(
            x_expanso, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)
        )
        x = torch.cat([x_skip, x_expanso], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net com 4 níveis de resolução.

    Parâmetros
    ----------
    num_classes : int
        4 no projeto (fundo + leve + moderada + crítica).
    in_channels : int
        3 (RGB normalizado ImageNet).
    base_filters : int
        Largura do primeiro nível (64 padrão clássico); reduzir para 32/16
        em cenários edge (Jetson).
    """

    def __init__(
        self, num_classes: int = 4, in_channels: int = 3, base_filters: int = 64
    ) -> None:
        super().__init__()
        f = base_filters
        self.inc = DoubleConv(in_channels, f)          # 64
        self.down1 = Down(f, f * 2)                    # 128
        self.down2 = Down(f * 2, f * 4)                # 256
        self.down3 = Down(f * 4, f * 8)                # 512
        self.down4 = Down(f * 8, f * 16)               # 1024 (gargalo)

        self.up1 = Up(f * 16, f * 8)
        self.up2 = Up(f * 8, f * 4)
        self.up3 = Up(f * 4, f * 2)
        self.up4 = Up(f * 2, f)

        self.outc = nn.Conv2d(f, num_classes, kernel_size=1)
        self._inicializar_pesos()

    def _inicializar_pesos(self) -> None:
        """Inicialização Kaiming (adequada a ReLU) em todas as convoluções."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)   # gargalo: contexto global, baixa resolução

        x = self.up1(x5, x4)  # recombina detalhes finos via skips...
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)   # logits [N, num_classes, H, W] — sem softmax


if __name__ == "__main__":
    modelo = UNet(num_classes=4)
    dummy = torch.randn(2, 3, 512, 512)
    saida = modelo(dummy)
    print(f"Entrada: {tuple(dummy.shape)} -> Saída: {tuple(saida.shape)}")
    total = sum(p.numel() for p in modelo.parameters())
    print(f"Parâmetros treináveis: {total / 1e6:.2f} M")
