# Dataset Download Instructions

Because Kaggle datasets require account authentication, download the dataset manually from:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Then place the CSV file at:

data/raw/creditcard.csv

Optional Kaggle CLI method:

```bash
pip install kaggle
mkdir -p ~/.kaggle
# place kaggle.json in ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip
```
