#!/usr/bin/env python3
"""
Experiment Manager for MemPrivacy-preserving Project

This utility helps manage experiment names and resolve conflicts automatically.
It provides functions to backup, rename, or clean up existing experiments.

Author: AI Assistant
Date: 2025
"""

import os
import shutil
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, List


class ExperimentManager:
    """Manages experiment directories and resolves naming conflicts."""
    
    def __init__(self, logs_dir: str = "[path/to/MemPrivacy-preserving/]logs"):
        """
        Initialize the experiment manager.
        
        Args:
            logs_dir: Path to the logs directory containing experiments
        """
        self.logs_dir = Path(logs_dir)
        if not self.logs_dir.exists():
            raise FileNotFoundError(f"Logs directory not found: {logs_dir}")
    
    def list_experiments(self) -> List[str]:
        """
        List all existing experiments.
        
        Returns:
            List of experiment names
        """
        experiments = []
        for item in self.logs_dir.iterdir():
            if item.is_dir():
                experiments.append(item.name)
        return sorted(experiments)
    
    def experiment_exists(self, name: str) -> bool:
        """
        Check if an experiment with the given name exists.
        
        Args:
            name: Experiment name to check
            
        Returns:
            True if experiment exists, False otherwise
        """
        return (self.logs_dir / name).exists()
    
    def backup_experiment(self, name: str, backup_suffix: Optional[str] = None) -> str:
        """
        Backup an existing experiment with timestamp.
        
        Args:
            name: Name of the experiment to backup
            backup_suffix: Optional suffix for backup name
            
        Returns:
            Name of the backup directory
        """
        exp_dir = self.logs_dir / name
        if not exp_dir.exists():
            raise FileNotFoundError(f"Experiment '{name}' not found")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if backup_suffix:
            backup_name = f"{name}_backup_{backup_suffix}_{timestamp}"
        else:
            backup_name = f"{name}_backup_{timestamp}"
        
        backup_dir = self.logs_dir / backup_name
        shutil.move(str(exp_dir), str(backup_dir))
        
        print(f"✅ Experiment '{name}' backed up to '{backup_name}'")
        return backup_name
    
    def delete_experiment(self, name: str, confirm: bool = False) -> bool:
        """
        Delete an existing experiment.
        
        Args:
            name: Name of the experiment to delete
            confirm: If True, skip confirmation prompt
            
        Returns:
            True if deleted successfully, False otherwise
        """
        exp_dir = self.logs_dir / name
        if not exp_dir.exists():
            print(f"❌ Experiment '{name}' not found")
            return False
        
        if not confirm:
            response = input(f"⚠️  Are you sure you want to delete experiment '{name}'? (y/N): ")
            if response.lower() != 'y':
                print("❌ Deletion cancelled")
                return False
        
        shutil.rmtree(exp_dir)
        print(f"✅ Experiment '{name}' deleted successfully")
        return True
    
    def generate_unique_name(self, base_name: str) -> str:
        """
        Generate a unique experiment name by appending version number.
        
        Args:
            base_name: Base name for the experiment
            
        Returns:
            Unique experiment name
        """
        counter = 1
        while True:
            new_name = f"{base_name}_v{counter}"
            if not self.experiment_exists(new_name):
                return new_name
            counter += 1
    
    def resolve_conflict(self, name: str, strategy: str = "backup") -> str:
        """
        Resolve experiment name conflict using specified strategy.
        
        Args:
            name: Conflicting experiment name
            strategy: Strategy to use ('backup', 'unique', 'delete')
            
        Returns:
            Resolved experiment name
        """
        if not self.experiment_exists(name):
            return name
        
        if strategy == "backup":
            self.backup_experiment(name)
            return name
        elif strategy == "unique":
            return self.generate_unique_name(name)
        elif strategy == "delete":
            if self.delete_experiment(name, confirm=True):
                return name
            else:
                return self.generate_unique_name(name)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def run_script_with_resolution(self, script_path: str, strategy: str = "backup") -> int:
        """
        Run a training script with automatic conflict resolution.
        
        Args:
            script_path: Path to the training script
            strategy: Strategy for resolving conflicts
            
        Returns:
            Exit code of the training script
        """
        script_path = Path(script_path)
        if not script_path.exists():
            print(f"❌ Script not found: {script_path}")
            return 1
        
        # Extract experiment name from script
        try:
            with open(script_path, 'r') as f:
                content = f.read()
            
            # Find --name parameter
            import re
            name_match = re.search(r'--name\s+(\S+)', content)
            if not name_match:
                print("❌ Could not find --name parameter in script")
                return 1
            
            original_name = name_match.group(1)
            print(f"📋 Found experiment name: {original_name}")
            
            # Resolve conflict if exists
            resolved_name = self.resolve_conflict(original_name, strategy)
            
            if resolved_name != original_name:
                print(f"🔄 Using new experiment name: {resolved_name}")
                # Create temporary script with new name
                temp_script = script_path.parent / f"temp_{script_path.name}"
                new_content = content.replace(f"--name {original_name}", f"--name {resolved_name}")
                with open(temp_script, 'w') as f:
                    f.write(new_content)
                temp_script.chmod(0o755)
                script_path = temp_script
            
            # Run the script
            print(f"🚀 Running experiment: {resolved_name}")
            result = subprocess.run([str(script_path)], cwd=script_path.parent.parent.parent)
            
            # Clean up temporary script
            if temp_script.exists():
                temp_script.unlink()
            
            return result.returncode
            
        except Exception as e:
            print(f"❌ Error running script: {e}")
            return 1


def main():
    """Main CLI interface for the experiment manager."""
    parser = argparse.ArgumentParser(description="Manage MemPrivacy-preserving experiments")
    parser.add_argument("--logs-dir", default="[path/to/MemPrivacy-preserving/]logs",
                       help="Path to logs directory")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # List command
    subparsers.add_parser("list", help="List all experiments")
    
    # Backup command
    backup_parser = subparsers.add_parser("backup", help="Backup an experiment")
    backup_parser.add_argument("name", help="Experiment name to backup")
    backup_parser.add_argument("--suffix", help="Backup suffix")
    
    # Delete command
    delete_parser = subparsers.add_parser("delete", help="Delete an experiment")
    delete_parser.add_argument("name", help="Experiment name to delete")
    delete_parser.add_argument("--force", action="store_true", help="Skip confirmation")
    
    # Run command
    run_parser = subparsers.add_parser("run", help="Run script with conflict resolution")
    run_parser.add_argument("script", help="Path to training script")
    run_parser.add_argument("--strategy", choices=["backup", "unique", "delete"], 
                           default="backup", help="Conflict resolution strategy")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    try:
        manager = ExperimentManager(args.logs_dir)
        
        if args.command == "list":
            experiments = manager.list_experiments()
            if experiments:
                print("📋 Existing experiments:")
                for exp in experiments:
                    print(f"  - {exp}")
            else:
                print("📋 No experiments found")
        
        elif args.command == "backup":
            manager.backup_experiment(args.name, args.suffix)
        
        elif args.command == "delete":
            manager.delete_experiment(args.name, args.force)
        
        elif args.command == "run":
            return manager.run_script_with_resolution(args.script, args.strategy)
        
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())


