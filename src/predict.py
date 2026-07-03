from utils import *
from preprocess import *
from train import *



# Model training ******************
lin_reg_model = LinearRegression()
lin_reg_model.fit(X_train, Y_train)


# Train prediction
training_prediction = lin_reg_model.predict(X_train)
training_prediction = training_prediction.clip(min=0)

# Training score
r2 = metrics.r2_score(Y_train, training_prediction)
print("R² Score:", r2)

# Plot
plt.figure(figsize=(8,6))
plt.scatter(Y_train, training_prediction)

# Ideal prediction line
plt.plot(
    [Y_train.min(), Y_train.max()],
    [Y_train.min(), Y_train.max()]
)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Price vs Predicted Price")
plt.show()


# Test prediction
testing_prediction = lin_reg_model.predict(X_test)
testing_prediction = testing_prediction.clip(min=0)

# Testing score
r2 = metrics.r2_score(Y_test, testing_prediction)
print("R² Score:", r2)

plt.figure(figsize=(8,6))
plt.scatter(Y_test, testing_prediction)
plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()]
)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Price vs Predicted Price")
plt.show()


# *** LASSO  REGRESSION ***

lass_reg_model = Lasso()
lass_reg_model.fit(X_train, Y_train)

# Training prediction
training_data_prediction = lass_reg_model.predict(X_train)
training_data_prediction = training_data_prediction.clip(min=0)

# Training score
error_score = metrics.r2_score(
    Y_train,
    training_data_prediction
)

print("Training R²:", error_score)

# Training plot
plt.figure(figsize=(8,6))

plt.scatter(Y_train, training_data_prediction)

plt.plot(
    [Y_train.min(), Y_train.max()],
    [Y_train.min(), Y_train.max()]
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("LASSO Training")
plt.show()


# Test prediction
testing_data_prediction = lass_reg_model.predict(X_test)
testing_data_prediction = testing_data_prediction.clip(min=0)

# Test score
error_score = metrics.r2_score(
    Y_test,
    testing_data_prediction
)

print("Testing R²:", error_score)

# Test plot
plt.figure(figsize=(8,6))

plt.scatter(Y_test, testing_data_prediction)

plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()]
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("LASSO Testing")
plt.show()