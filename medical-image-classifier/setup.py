"""
Setup script for Medical Image Classifier

This script helps set up the environment and create initial sample data.
"""

import os
import sys
import subprocess
from pathlib import Path


def check_python_version():
    """Check if Python version is compatible."""
    print("Checking Python version...")
    
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True


def install_requirements():
    """Install required packages."""
    print("\nInstalling required packages...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False


def create_sample_data():
    """Create sample dataset."""
    print("\nCreating sample dataset...")
    
    try:
        from create_sample_data import create_sample_dataset
        create_sample_dataset(num_samples_per_class=20)  # Smaller dataset for quick setup
        print("✅ Sample dataset created successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to create sample dataset: {e}")
        return False


def run_system_test():
    """Run system test."""
    print("\nRunning system test...")
    
    try:
        result = subprocess.run([sys.executable, "test_system.py"], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ System test passed")
            return True
        else:
            print("❌ System test failed")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False
    except Exception as e:
        print(f"❌ Failed to run system test: {e}")
        return False


def main():
    """Main setup function."""
    print("🏥 Medical Image Classifier - Setup")
    print("=" * 40)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Create sample data
    if not create_sample_data():
        return False
    
    # Run system test
    if not run_system_test():
        print("⚠️  System test failed, but setup completed")
        print("You can still try to run the system manually")
    
    print("\n🎉 Setup completed successfully!")
    print("\nQuick start commands:")
    print("1. Train model:     python src/train.py")
    print("2. Test prediction: python src/predict.py --image dataset/train/Normal/normal_000.png")
    print("3. Start web app:   python app.py")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)


