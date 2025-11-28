#!/bin/bash
# GeoCLIP Environment Setup Script
# Automatically creates a clean conda environment with all dependencies

set -e  # Exit on error

echo "=========================================="
echo "GeoCLIP Environment Setup"
echo "=========================================="
echo ""

# Detect platform
if [[ $(uname -m) == 'arm64' ]]; then
    PLATFORM="Apple Silicon"
    INSTALL_MLX=true
else
    PLATFORM="Intel/Other"
    INSTALL_MLX=false
fi

echo "Detected platform: $PLATFORM"
echo ""

# Environment name
ENV_NAME="geoclip"

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "❌ Conda not found. Please install Miniconda or Anaconda first."
    echo "   Download from: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# Check if environment already exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "⚠️  Environment '${ENV_NAME}' already exists."
    read -p "Do you want to remove it and create a fresh one? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing environment..."
        conda env remove -n ${ENV_NAME} -y
    else
        echo "Aborting. To use the existing environment:"
        echo "  conda activate ${ENV_NAME}"
        exit 0
    fi
fi

echo ""
echo "Creating conda environment '${ENV_NAME}'..."
conda create -n ${ENV_NAME} python=3.12 -y

echo ""
echo "Activating environment..."
eval "$(conda shell.bash hook)"
conda activate ${ENV_NAME}

echo ""
echo "Installing core dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

if [ "$INSTALL_MLX" = true ]; then
    echo ""
    echo "Installing MLX (Apple Silicon acceleration)..."
    pip install -r requirements-mlx.txt
fi

echo ""
echo "Installing GeoCLIP..."
pip install -e .

echo ""
echo "=========================================="
echo "✅ Setup Complete!"
echo "=========================================="
echo ""
echo "Environment: ${ENV_NAME}"
echo "Python: $(python --version)"
echo "Platform: ${PLATFORM}"
if [ "$INSTALL_MLX" = true ]; then
    echo "MLX: ✅ Installed"
else
    echo "MLX: ❌ Not installed (not on Apple Silicon)"
fi
echo ""
echo "To activate the environment:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "To test the installation:"
echo "  python test_mlx_compatibility.py"
echo ""
echo "To use GeoCLIP:"
echo "  python -c 'from geoclip import GeoCLIP; print(\"✅ Ready!\")'"
echo ""
