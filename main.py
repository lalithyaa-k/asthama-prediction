from src.preprocessing import get_all_datasets
from src.models import run_all_datasets

def main():
    datasets = get_all_datasets()
    run_all_datasets(datasets)

if __name__ == "__main__":
    main()