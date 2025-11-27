#!/usr/bin/env python
"""
Check and install missing dependencies for mia_attacks attack scripts.
This script checks which packages are missing and installs them using conda or pip.
"""

import subprocess
import sys
import importlib

def check_package(package_name, import_name=None):
    """Check if a package is installed."""
    if import_name is None:
        import_name = package_name
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        return False

def install_with_conda(package):
    """Try to install package using conda."""
    try:
        subprocess.run(['conda', 'install', '-y', package], check=True, 
                      stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

def install_with_pip(package):
    """Try to install package using pip."""
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', package], 
                      check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except subprocess.CalledProcessError:
        return False

def main():
    """Main function to check and install dependencies."""
    packages = [
        ('nltk', 'nltk', 'nltk==3.6.3'),
        ('pandas', 'pandas', 'pandas==1.4.3'),
        ('pyarrow', 'pyarrow', 'pyarrow==7.0.0'),
        ('fastparquet', 'fastparquet', 'fastparquet==0.8.1'),
        ('open_clip', 'open_clip', 'open-clip-torch==1.3.0'),
        ('sklearn', 'sklearn', 'scikit-learn==1.1.2'),
        ('termcolor', 'termcolor', 'termcolor==1.1.0'),
        ('webdataset', 'webdataset', 'webdataset==0.2.5'),
        ('braceexpand', 'braceexpand', 'braceexpand==0.1.7'),
    ]
    
    missing_packages = []
    
    print("Checking dependencies...")
    print("=" * 50)
    
    for package_name, import_name, pip_package in packages:
        if check_package(package_name, import_name):
            print(f"✓ {package_name} is installed")
        else:
            print(f"✗ {package_name} is NOT installed")
            missing_packages.append((package_name, pip_package))
    
    if not missing_packages:
        print("\nAll packages are installed!")
        
        # Download nltk data if nltk is installed
        if check_package('nltk'):
            print("\nDownloading nltk data...")
            try:
                import nltk
                import ssl
                try:
                    _create_unverified_https_context = ssl._create_unverified_context
                except AttributeError:
                    pass
                else:
                    ssl._create_unverified_context = _create_unverified_https_context
                
                nltk.download('stopwords', quiet=True)
                nltk.download('punkt', quiet=True)
                print("✓ nltk data downloaded successfully")
            except Exception as e:
                print(f"✗ Failed to download nltk data: {e}")
        
        return 0
    
    print(f"\nFound {len(missing_packages)} missing packages.")
    print("Attempting to install...")
    print("=" * 50)
    
    failed = []
    for package_name, pip_package in missing_packages:
        print(f"\nInstalling {package_name}...")
        # Try conda first, then pip
        if install_with_conda(package_name):
            print(f"✓ {package_name} installed via conda")
        elif install_with_pip(pip_package):
            print(f"✓ {package_name} installed via pip")
        else:
            print(f"✗ Failed to install {package_name}")
            failed.append(package_name)
    
    if failed:
        print(f"\nFailed to install: {failed}")
        print("Please install them manually:")
        for package_name, pip_package in missing_packages:
            if package_name in failed:
                print(f"  pip install {pip_package}")
        return 1
    
    print("\nAll packages installed successfully!")
    return 0

if __name__ == '__main__':
    sys.exit(main())

