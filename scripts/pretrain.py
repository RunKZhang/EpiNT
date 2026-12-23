import argparse

from epint.tasks.pretrain import Pretrain
from epint.utils.config import Config
from epint.utils.tools import parse_config


def pretrain(args):
    Pretrain(args).train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--default_config_path", default="configs/default.yaml")
    parser.add_argument("--pretrain_config_path", default="configs/pretrain_configs.yaml")
    args = parser.parse_args()
    config = Config(args, args.pretrain_config_path, args.default_config_path, verbose=False).parse()
    pretrain(parse_config(config))
