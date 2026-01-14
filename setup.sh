#!/bin/bash

# Setup script for Government Document Verification System

echo "Setting up Government Document Verification System..."
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    echo "✓ Dependencies installed"
else
    echo "⚠ requirements.txt not found"
fi

# Create .env from example if it doesn't exist
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        echo ""
        echo "Creating .env file from .env.example..."
        cp .env.example .env
        echo "✓ .env file created (please update with your values)"
    fi
fi

# Create config.yaml from example if it doesn't exist
if [ ! -f "config/config.yaml" ]; then
    if [ -f "config/config.example.yaml" ]; then
        echo ""
        echo "Creating config.yaml from config.example.yaml..."
        cp config/config.example.yaml config/config.yaml
        echo "✓ config.yaml created (please update with your settings)"
    fi
fi

echo ""
echo "=========================================="
echo "Setup complete!"
echo ""
echo "To activate the virtual environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "Next steps:"
echo "  1. Update .env with your configuration"
echo "  2. Update config/config.yaml with your settings"
echo "  3. Install system dependencies (Tesseract, Poppler, etc.)"
echo "     See DEPENDENCIES.md for details"
echo "=========================================="
