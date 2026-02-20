import sys
from openevolve.cli import main

if __name__ == "__main__":
    sys.exit(main(package="prepared_4", max_concurrent=2))