from registers import load_config, build_from_config
from utils.import_utils import import_symbols
import_symbols("datasets")

if __name__ == "__main__":

    configs = load_config("acdc_config.yaml")
    train_dataloader = build_from_config(configs['train_dataloader'])
    for i, data in enumerate(train_dataloader):
        print(data)

    test_dataloader = build_from_config(configs['test_dataloader'])
    for i, data in enumerate(test_dataloader):
        print(data)

    valid_dataloader = build_from_config(configs['valid_dataloader'])
    for i, data in enumerate(test_dataloader):
        print(data)