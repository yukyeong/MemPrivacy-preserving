import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import util
import sys
import os
from tqdm import tqdm
import torch.nn.functional as F

# Add script/eval to path for mia_eval import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'script', 'eval'))
from mia_eval import evaluate_mia_metrics, print_mia_metrics

class Attack_M(torch.nn.Module): 
    def __init__(self, feat_dim):
        super(Attack_M, self).__init__()
        self.fc1 = nn.Linear(feat_dim,512) ## ViT-B-32 : 1024 / ViT-B-16 : 1024 / RN 50 : 2048
        self.fc2 = nn.Linear(512,256)
        self.fc3 = nn.Linear(256,128)
        self.fc4 = nn.Linear(128,2)        
        self.relu = torch.nn.ReLU() # instead of Heaviside step fn
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x) # instead of Heaviside step fn
        x = self.fc2(x)
        x = self.relu(x) # instead of Heaviside step fn    
        x = self.fc3(x)
        x = self.relu(x) # instead of Heaviside step fn            
        output = self.fc4(x) # instead of Heaviside step fn        
        return output


class Baseline_M(torch.nn.Module): 
    def __init__(self, feat_dim):
        super(Baseline_M, self).__init__()
        self.fc1 = nn.Linear(feat_dim,512) ## ViT-B-32 : 1024 / ViT-B-16 : 1024 / RN 50 : 2048
        self.fc2 = nn.Linear(512,256)
        self.fc3 = nn.Linear(256,128)
        self.fc4 = nn.Linear(128,2)        
        self.relu = torch.nn.ReLU() # instead of Heaviside step fn
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x) # instead of Heaviside step fn
        x = self.fc2(x)
        x = self.relu(x) # instead of Heaviside step fn    
        x = self.fc3(x)
        x = self.relu(x) # instead of Heaviside step fn            
        output = self.fc4(x) # instead of Heaviside step fn        
        return output

# Define the weight orthogonality regularization
def weight_orthogonality_regularizer(model, lambda_reg):
    ortho_loss = 0
    for name, param in model.named_parameters():
        if 'weight' in name:
            W = param.view(param.size(0), -1)
            WT_W = torch.matmul(torch.transpose(W, 0, 1), W)
            ortho_loss += torch.norm(WT_W - torch.eye(WT_W.size(0)).to(W.device))
    ortho_loss *= lambda_reg
    return ortho_loss


def train_attackmodel(args, selected_t_feat_lst_tar, selected_nt_feat_lst_tar, true_train, pseudo_train, train_threshold, device):
    
    # Debug: Print lengths before stacking
    print(f"DEBUG train_attackmodel: len(selected_t_feat_lst_tar) = {len(selected_t_feat_lst_tar)}")
    print(f"DEBUG train_attackmodel: len(selected_nt_feat_lst_tar) = {len(selected_nt_feat_lst_tar)}")
    print(f"DEBUG train_attackmodel: true_train = {true_train}, pseudo_train = {pseudo_train}")
    
    if len(selected_t_feat_lst_tar) == 0:
        raise RuntimeError("selected_t_feat_lst_tar is empty! No member/pseudo-member samples were collected. "
                          "Check: 1) CC3M data loading, 2) threshold filtering, 3) caption matching")
    if len(selected_nt_feat_lst_tar) == 0:
        raise RuntimeError("selected_nt_feat_lst_tar is empty! No non-member samples were collected. "
                          "Check: 1) MSCOCO/ImageNet-Sketch data loading, 2) threshold filtering")
    
    X1 = torch.stack(selected_t_feat_lst_tar) ## pseudo-train
    X2 = torch.stack(selected_nt_feat_lst_tar) 
    
    ### Sensitivity to Nontrain size 
    if args.nt_length == 3000 and args.t_length == 7000:
        min_num = 5000    
    elif args.nt_length == 7000 and args.t_length == 10000:
        min_num = 5000        
    elif args.nt_length == 15000 and args.t_length == 15000:
        min_num = 10000  
    elif args.nt_length == 15000 and args.t_length == 30000:
        min_num = 9000          
    elif args.nt_length == 20000 and args.t_length == 30000:
        min_num = 30000
    elif args.nt_length == 20000 and args.t_length == 50000:
        min_num = 30000     
    elif args.nt_length == 20000 and args.t_length == 100000:
        min_num = 30000      
    elif args.nt_length == 20000 and args.t_length == 150000:
        min_num = 30000          
    elif args.nt_length == 30000 and args.t_length == 50000:
        min_num = 50000
    elif args.nt_length == 30000 and args.t_length == 60000:
        min_num = 70000
    elif args.nt_length == 40000 and args.t_length == 70000:
        min_num = 89000
    else:
        min_num = min(len(selected_t_feat_lst_tar), len(selected_nt_feat_lst_tar))
        
    ################################################## random sampling
    X1_choice = np.random.choice(np.arange(len(X1)), size=min_num, replace=False) ## pseudo-train
    X2_choice = np.random.choice(np.arange(len(X2)), size=min_num, replace=False)    
    ################################################## mislabel rate 
    pseudo_t = np.arange(true_train, len(selected_t_feat_lst_tar)) ## pseudo-train
    pseudo_t_ind = np.intersect1d(pseudo_t, X1_choice)  ## selected_pseudo-train
    mis_rate = len(pseudo_t_ind)/(len(X1_choice)+len(X2_choice))
    ##################################################
    X1 = X1[X1_choice] 
    X2 = X2[X2_choice]
    
    Y1 = torch.ones(len(X1)).to(dtype = torch.long)
    Y2 = torch.zeros(len(X2)).to(dtype = torch.long)
    ##################################################    
    # Determine feature dimension from model name or feature shape
    # First try to infer from feature shape (most reliable)
    if len(X1) > 0:
        feat_dim = X1.shape[1]  # Use actual feature dimension from collected features
        print(f"DEBUG: Inferred feat_dim={feat_dim} from feature shape {X1.shape}")
    else:
        # Fallback to model name mapping
        model_name_lower = args.model.lower() if hasattr(args, 'model') else ''
        if "vit-b-32" in model_name_lower or "vit_b_32" in model_name_lower:
            feat_dim = 1024
        elif "vit-b-16" in model_name_lower or "vit_b_16" in model_name_lower:
            feat_dim = 1024
        elif "vit-l-14" in model_name_lower or "vit_l_14" in model_name_lower:
            feat_dim = 1536
        elif "rn50" in model_name_lower or "resnet50" in model_name_lower:
            feat_dim = 2048
        elif "rn101" in model_name_lower or "resnet101" in model_name_lower:
            feat_dim = 1024
        elif "efficientnet" in model_name_lower:
            feat_dim = 1280  # EfficientNet-B0 typically has 1280-dim features
        elif "mobilenet" in model_name_lower:
            feat_dim = 1280  # MobileNet typically has 1280-dim features
        elif "mobilevit" in model_name_lower:
            feat_dim = 640  # MobileViT typically has 640-dim features
        elif "swin" in model_name_lower:
            feat_dim = 768  # Swin-Tiny typically has 768-dim features
        elif "rn18" in model_name_lower or "resnet18" in model_name_lower:
            feat_dim = 512  # ResNet18 typically has 512-dim features
        else:
            # Last resort: try to infer from feature shape if available
            if len(X1) > 0:
                feat_dim = X1.shape[1]
            else:
                raise ValueError(f"Cannot determine feat_dim for model '{args.model}'. "
                               f"Please specify feat_dim or ensure features are collected.")
        print(f"DEBUG: Using feat_dim={feat_dim} from model name '{args.model}'")
        
    attack_model = Attack_M(feat_dim).to(device)

    learning_rate = 0.001
    batch_size_attack = 32
    num_epochs = 15

    data = torch.cat( [X1 , X2] ) 
    labels = torch.cat( [Y1 , Y2] ) 
    
    print(util.magenta(f"To train an attack model, Member shape is : {X1.shape}"))
    print(util.magenta(f"To train an attack model, Non-member shape is : {X2.shape}"))
    print(util.magenta(f"To train an attack model, Data shape is : {data.shape}"))
    print(util.magenta(f"To train an attack model, Label shape is : {labels.shape}"))

    dataset = torch.utils.data.TensorDataset(data, labels)

    # Split the dataset into a train and test set using the `random_split` method
    train_size = int(0.9 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

    # Check the size of the train and test sets
    print(util.magenta(f"Size of train set : {len(train_dataset)}"))
    print(util.magenta(f"Size of test set : {len(test_dataset)}"))
    
    # Create DataLoaders for the train and test sets
    train_loader = DataLoader(train_dataset, batch_size=batch_size_attack, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size_attack, shuffle=False)

    # Initialize the model, optimizer, and criterion
    optimizer = optim.Adam(attack_model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    # Weight orthogonality regularization parameter (from mia_attacks paper)
    # Main attack model uses weight orthogonal regularization for stronger attack capability
    lambda_ortho = getattr(args, 'ortho_lambda', 0.01)  # Default regularization strength
    use_ortho_reg = getattr(args, 'use_ortho_reg', True)  # Enable by default for main attack model

    patience = 3
    best_val_loss = float('inf')
    no_improvement_epochs = 0
    best_metrics = None

    # Train the model with progress bar and comprehensive metrics
    print(util.magenta("=" * 80))
    print(util.magenta("Training Attack Model"))
    print(util.magenta("=" * 80))
    
    for epoch in range(num_epochs):
        attack_model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        # Training phase with progress bar
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", 
                         ncols=100, leave=False)
        for inputs, labels in train_pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = attack_model(inputs)
            loss = criterion(outputs, labels)
            
            # Apply weight orthogonality regularization for stronger attack capability
            # This is the key difference between main attack model and baseline model
            if use_ortho_reg:
                ortho_loss = weight_orthogonality_regularizer(attack_model, lambda_ortho)
                loss = loss + ortho_loss
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            # Update progress bar
            train_pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * train_correct / train_total:.2f}%'
            })
        
        avg_train_loss = train_loss / len(train_loader)
        train_acc = train_correct / train_total
        
        # Evaluation phase with progress bar
        attack_model.eval()
        val_loss = 0.0
        all_predictions = []
        all_scores = []
        all_labels = []
        
        test_pbar = tqdm(test_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Eval]", 
                        ncols=100, leave=False)
        with torch.no_grad():
            for inputs, labels in test_pbar:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = attack_model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                # Get predictions and scores
                _, predicted = torch.max(outputs.data, 1)
                scores = F.softmax(outputs.data, dim=1)[:, 1].cpu().numpy()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_scores.extend(scores)
                all_labels.extend(labels.cpu().numpy())
                
                # Update progress bar
                test_pbar.set_postfix({
                    'loss': f'{loss.item():.4f}'
                })
        
        val_loss /= len(test_loader)
        
        # Calculate comprehensive MIA metrics
        all_labels = np.array(all_labels)
        all_scores = np.array(all_scores)
        all_predictions = np.array(all_predictions)
        
        # Compute all MIA metrics
        mia_metrics = evaluate_mia_metrics(all_labels, all_scores, all_predictions)
        
        # Print epoch summary
        print(util.magenta("=" * 80))
        print(util.magenta(f"Epoch {epoch+1}/{num_epochs} Summary"))
        print(util.magenta("=" * 80))
        print(util.magenta(f"Train Loss: {avg_train_loss:.4f} | Train ACC: {train_acc:.4f}"))
        print(util.magenta(f"Val Loss: {val_loss:.4f}"))
        print(util.magenta("-" * 80))
        
        # Print comprehensive MIA metrics
        print_mia_metrics(mia_metrics, prefix=f"[Epoch {epoch+1}]")
        print(util.magenta("=" * 80))
        print()
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improvement_epochs = 0
            best_metrics = mia_metrics.copy()
        else:
            no_improvement_epochs += 1

        if no_improvement_epochs >= patience:
            print(util.magenta(f'Early stopping after {epoch+1} epochs'))
            print(util.magenta("Best metrics:"))
            print_mia_metrics(best_metrics, prefix="[Best]")
            break
    
    # Print final summary
    print(util.magenta("=" * 80))
    print(util.magenta("Training Completed"))
    print(util.magenta("=" * 80))
    print(util.magenta(f"Mislabel rate: {mis_rate:.4f}"))
    print(util.magenta(f"Best validation loss: {best_val_loss:.4f}"))
    if best_metrics is not None:
        print(util.magenta("Final best metrics:"))
        print_mia_metrics(best_metrics, prefix="[Final]")
    print(util.magenta("=" * 80))
    
    return attack_model, mis_rate

