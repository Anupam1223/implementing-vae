from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import yaml
import os
def get_project_root():
    """Gets the absolute path to the project root, regardless of where the script is run."""
    # __file__ gets the path of predict.py. We go up one level to 'src', then up again to the root.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(script_dir)

def load_config():
    config_path = os.path.join(get_project_root(), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)
config_data = load_config()
transform = transforms.Compose([
    transforms.ToTensor(), # Converts to [0, 1] range and C, H, W format
    # We don't normalize for VAEs with Bernoulli output,
    # as pixel values are treated as probabilities.
])

train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root="./data", train=False, transform=transform, download=True)

train_loader = DataLoader(dataset=train_dataset, batch_size=config_data["training"]["batch_size"], shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=config_data["training"]["batch_size"], shuffle=False)