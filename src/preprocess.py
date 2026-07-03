from utils import *

# Load dataset
car_dataset = pd.read_csv('car_dataset.csv')

# Basic inspection
print(car_dataset.head())
print(car_dataset.shape)
car_dataset.info()
print(car_dataset.isnull().sum())

# Distribution of categorical columns
print(car_dataset['fuel'].value_counts())
print(car_dataset['seller_type'].value_counts())
print(car_dataset['transmission'].value_counts())

# One-hot encoding for categorical variables
car_dataset = pd.get_dummies(
    car_dataset,
    columns=['fuel', 'seller_type', 'transmission', 'owner'],
    drop_first=True
)

# Convert boolean columns created by get_dummies into integers
car_dataset = car_dataset.astype(int, errors='ignore')
print(car_dataset.head())
