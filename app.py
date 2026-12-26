import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="6G Quantized CSI Compression", layout="wide")

class UEEncoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(32 * 8 * 8, latent_dim)

    def forward(self, x):
        x = self.conv(x)
        x = x.reshape(x.size(0), -1)
        return self.fc(x)

class RefineBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(2),
        )

    def forward(self, x):
        return x + self.block(x)

class BSDecoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 2 * 32 * 32)
        self.refine1 = RefineBlock()
        self.refine2 = RefineBlock()
        self.final_conv = nn.Conv2d(2, 2, kernel_size=3, padding=1)

    def forward(self, z):
        x = self.fc(z).reshape(z.size(0), 2, 32, 32)
        x = self.refine1(x)
        x = self.refine2(x)
        return self.final_conv(x)

class CSIAutoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = UEEncoder(latent_dim)
        self.decoder = BSDecoder(latent_dim)

    def forward(self, x):
        return self.decoder(self.encoder(x))

@st.cache_resource
def load_assets():
    with open("models/benchmark_results.json", "r") as f:
        benchmarks = json.load(f)
    samples = np.load("data/X_test_sample.npy")
    return benchmarks, samples

@st.cache_resource
def load_models(cr_key, variant):
    latent_dim = 512 if cr_key == "cr4" else 128
    base = CSIAutoencoder(latent_dim)
    base.load_state_dict(torch.load(f"models/baseline_fp32_{cr_key}.pth", map_location="cpu", weights_only=True))
    base.eval()
    decoder = base.decoder.eval()

    if variant == "FP32 (Baseline)":
        encoder = base.encoder.eval()
    elif variant == "FP16":
        encoder = UEEncoder(latent_dim).half()
        encoder.load_state_dict(torch.load(f"models/encoder_fp16_{cr_key}.pth", map_location="cpu", weights_only=True))
        encoder = encoder.float().eval()
    elif variant == "INT8":
        encoder = torch.ao.quantization.quantize_dynamic(UEEncoder(latent_dim), {nn.Linear}, dtype=torch.qint8)
        encoder.load_state_dict(torch.load(f"models/encoder_int8_{cr_key}.pth", map_location="cpu", weights_only=False))
        encoder.eval()
    else:
        encoder = torch.ao.quantization.quantize_dynamic(UEEncoder(latent_dim), {nn.Linear}, dtype=torch.qint8)
        encoder.load_state_dict(torch.load(f"models/encoder_pruned50_int8_{cr_key}.pth", map_location="cpu", weights_only=False))
        encoder.eval()

    return encoder, decoder

def compute_nmse_db(x_true, x_pred):
    mse = torch.sum((x_true - x_pred) ** 2)
    power = torch.sum(x_true ** 2) + 1e-8
    return 10.0 * torch.log10((mse / power) + 1e-12).item()

st.title("6G Edge-Friendly Quantized CSI Compression")
st.caption("Asymmetric Deep Autoencoder on 3GPP CDL-A Massive MIMO Channels (NVIDIA Sionna + PyTorch)")

benchmarks, X_samples = load_assets()

with st.sidebar:
    st.header("Configuration")
    cr_choice = st.selectbox("Compression Ratio", ["CR = 1/4 (latent=512)", "CR = 1/16 (latent=128)"])
    cr_key = "cr4" if "1/4" in cr_choice else "cr16"

    variant = st.selectbox("UE Encoder Mode", ["FP32 (Baseline)", "FP16", "INT8", "50% Pruned + INT8"])
    sample_idx = st.slider("3GPP CDL-A Test Sample", 0, len(X_samples) - 1, 0)

row = next(r for r in benchmarks[cr_key] if r["variant"] == variant)
fp32_size = benchmarks[cr_key][0]["size_kb"]
reduction = fp32_size / row["size_kb"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test Set NMSE", f"{row['nmse_db']:.2f} dB")
c2.metric("UE Encoder Size", f"{row['size_kb']:.1f} KB", f"{reduction:.1f}x smaller" if reduction > 1.05 else "Baseline")
c3.metric("CPU Inference Latency", f"{row['latency_ms']:.3f} ms")
c4.metric("Base Station Decoder", "FP32 (Frozen)")

encoder, decoder = load_models(cr_key, variant)
x_in = torch.tensor(X_samples[sample_idx:sample_idx + 1])
with torch.no_grad():
    z = encoder(x_in)
    x_rec = decoder(z.float())

sample_nmse = compute_nmse_db(x_in, x_rec)
st.subheader(f"Live Angular-Delay CSI Reconstruction (Sample #{sample_idx} NMSE: {sample_nmse:.2f} dB)")

def to_mag(t):
    arr = t[0].numpy()
    return np.sqrt(arr[0]**2 + arr[1]**2)

mag_true = to_mag(x_in)
mag_rec  = to_mag(x_rec)
mag_err  = np.abs(mag_true - mag_rec)
vmax = mag_true.max()

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (img, title, vm, cmap) in zip(axes, [
    (mag_true, "Ground Truth CSI |H|", vmax, "viridis"),
    (mag_rec,  f"Reconstructed ({variant})", vmax, "viridis"),
    (mag_err,  "Absolute Error |True - Rec|", vmax * 0.25, "inferno"),
]):
    im = ax.imshow(img, cmap=cmap, vmin=0, vmax=vm, aspect="auto")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Delay Tap")
    ax.set_ylabel("Angular Bin")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
st.pyplot(fig)

st.divider()
st.subheader("Publication-Grade Benchmark Figures")
col_a, col_b = st.columns(2)
col_a.image("plots/fig1_nmse_comparison.png", caption="NMSE Comparison Across Compression & Quantization Modes", use_container_width=True)
col_b.image("plots/fig2_pareto_size_vs_nmse.png", caption="Edge-Deployment Pareto Frontier (Size vs. Accuracy)", use_container_width=True)