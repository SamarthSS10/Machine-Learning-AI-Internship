{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "17b56424-9fe1-465d-b127-caa0564c59d0",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "First 10 rows:\n",
      "   area    price\n",
      "0   500  1500000\n",
      "1   650  1900000\n",
      "2   800  2300000\n",
      "3   900  2600000\n",
      "4  1000  2900000\n",
      "5  1200  3400000\n",
      "6  1350  3800000\n",
      "7  1500  4200000\n",
      "8  1700  4700000\n",
      "9  1900  5200000\n",
      "\n",
      "MAE: 35689.417860901995\n",
      "MSE: 2221726113.4801593\n",
      "RMSE: 47135.18975754907\n",
      "R2 Score: 0.9994563476068157\n",
      "\n",
      "Slope: 2571.532669419479\n",
      "Intercept: 292688.851105175\n"
     ]
    },
    {
     "name": "stdin",
     "output_type": "stream",
     "text": [
      "\n",
      "Enter house area:  1234\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Predicted House Price: Rs. 3465960.17\n"
     ]
    }
   ],
   "source": [
    "# import pandas as pd\n",
    "import numpy as np\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.linear_model import LinearRegression\n",
    "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n",
    "\n",
    "# 1. Load dataset\n",
    "data = pd.read_csv(\"house_prices.csv\")\n",
    "\n",
    "print(\"First 10 rows:\")\n",
    "print(data.head(10))\n",
    "\n",
    "# 2. Select input and output\n",
    "X = data[['area']]\n",
    "y = data['price']\n",
    "\n",
    "# 3. Split dataset\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.2, random_state=42\n",
    ")\n",
    "\n",
    "# 4. Train model\n",
    "model = LinearRegression()\n",
    "model.fit(X_train, y_train)\n",
    "\n",
    "# 5. Predict values\n",
    "y_pred = model.predict(X_test)\n",
    "\n",
    "# 6. Evaluate model\n",
    "print(\"\\nMAE:\", mean_absolute_error(y_test, y_pred))\n",
    "print(\"MSE:\", mean_squared_error(y_test, y_pred))\n",
    "print(\"RMSE:\", np.sqrt(mean_squared_error(y_test, y_pred)))\n",
    "print(\"R2 Score:\", r2_score(y_test, y_pred))\n",
    "\n",
    "# 7. Display slope and intercept\n",
    "print(\"\\nSlope:\", model.coef_[0])\n",
    "print(\"Intercept:\", model.intercept_)\n",
    "\n",
    "# 8. Predict house price\n",
    "area = float(input(\"\\nEnter house area: \"))\n",
    "price = model.predict(pd.DataFrame({'area': [area]}))\n",
    "\n",
    "print(\"Predicted House Price: Rs.\", round(price[0], 2))\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "e73a698d-fae3-4581-8cb5-058edce8e203",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python [conda env:base] *",
   "language": "python",
   "name": "conda-base-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
