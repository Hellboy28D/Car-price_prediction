from statistics import linear_regression
from utils import *
from preprocess import *




# Convert boolean columns created by get_dummies into integers

car_dataset = car_dataset.astype(int, errors='ignore')

print(car_dataset.head())

# Features and target

X = car_dataset.drop(['name', 'selling_price'], axis=1)

Y = car_dataset['selling_price']

print(X.head())

# Train-test split

X_train, X_test, Y_train, Y_test = train_test_split(

    X,

    Y,

    test_size=0.1,

    random_state=2

)

# Model training

lin_reg_model = LinearRegression()
lin_reg_model.fit(X_train, Y_train)
