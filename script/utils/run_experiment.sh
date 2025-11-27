#!/bin/bash

# Smart experiment runner that handles name conflicts automatically
# Usage: ./run_experiment.sh <script_path> [options]

set -e

SCRIPT_PATH="$1"
shift

if [ -z "$SCRIPT_PATH" ]; then
    echo "Usage: $0 <script_path> [options]"
    echo "Example: $0 script/baseline/RN50_imagenet_baseline.sh"
    exit 1
fi

if [ ! -f "$SCRIPT_PATH" ]; then
    echo "Error: Script file '$SCRIPT_PATH' not found"
    exit 1
fi

# Function to extract experiment name from script
extract_experiment_name() {
    local script_file="$1"
    grep -o '--name [^ ]*' "$script_file" | tail -1 | awk '{print $2}'
}

# Function to backup existing experiment
backup_experiment() {
    local exp_name="$1"
    local logs_dir="[path/to/MemPrivacy-preserving/]logs"
    local exp_dir="$logs_dir/$exp_name"
    
    if [ -d "$exp_dir" ]; then
        local timestamp=$(date +"%Y%m%d_%H%M%S")
        local backup_name="${exp_name}_backup_${timestamp}"
        local backup_dir="$logs_dir/$backup_name"
        
        echo "Backing up existing experiment to: $backup_name"
        mv "$exp_dir" "$backup_dir"
        echo "Backup completed: $backup_dir"
    fi
}

# Function to generate unique experiment name
generate_unique_name() {
    local base_name="$1"
    local logs_dir="[path/to/MemPrivacy-preserving/]logs"
    local counter=1
    local new_name="${base_name}_v${counter}"
    
    while [ -d "$logs_dir/$new_name" ]; do
        counter=$((counter + 1))
        new_name="${base_name}_v${counter}"
    done
    
    echo "$new_name"
}

# Main execution
echo "=== Smart Experiment Runner ==="
echo "Script: $SCRIPT_PATH"

# Extract current experiment name
ORIGINAL_NAME=$(extract_experiment_name "$SCRIPT_PATH")
echo "Original experiment name: $ORIGINAL_NAME"

# Check if experiment exists
LOGS_DIR="[path/to/MemPrivacy-preserving/]logs"
EXP_DIR="$LOGS_DIR/$ORIGINAL_NAME"

if [ -d "$EXP_DIR" ]; then
    echo "Experiment '$ORIGINAL_NAME' already exists!"
    echo "Options:"
    echo "1. Backup and continue (recommended)"
    echo "2. Generate unique name"
    echo "3. Delete existing and continue"
    echo "4. Exit"
    
    read -p "Choose option (1-4): " choice
    
    case $choice in
        1)
            backup_experiment "$ORIGINAL_NAME"
            ;;
        2)
            NEW_NAME=$(generate_unique_name "$ORIGINAL_NAME")
            echo "Using new experiment name: $NEW_NAME"
            
            # Create temporary script with new name
            TEMP_SCRIPT=$(mktemp)
            sed "s/--name $ORIGINAL_NAME/--name $NEW_NAME/g" "$SCRIPT_PATH" > "$TEMP_SCRIPT"
            chmod +x "$TEMP_SCRIPT"
            SCRIPT_PATH="$TEMP_SCRIPT"
            ;;
        3)
            echo "Deleting existing experiment directory..."
            rm -rf "$EXP_DIR"
            ;;
        4)
            echo "Exiting..."
            exit 0
            ;;
        *)
            echo "Invalid option. Exiting..."
            exit 1
            ;;
    esac
fi

echo "Running experiment..."
echo "Command: bash $SCRIPT_PATH $@"

# Run the experiment
cd /data/august/MemPrivacy-preserving
bash "$SCRIPT_PATH" "$@"

# Clean up temporary script if created
if [[ "$SCRIPT_PATH" == /tmp/* ]]; then
    rm -f "$SCRIPT_PATH"
fi

echo "Experiment completed!"


