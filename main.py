import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('Salary_dataset.csv')

xTrain = df["YearsExperience"].to_numpy()


yResult = df["Salary"].to_numpy()




#Plot the data set
plt.scatter(xTrain, yResult, marker="x")
plt.title("Years of experience vs Salary")
plt.xlabel("Years of Experience")
plt.ylabel("Salary in USD")
plt.show()


def calculatePredictions(x,w,b):
    predictions = []
    for i in range(x.shape[0]):
        predictions.append(x[i] * w + b)
    return predictions

w = 20000
b = 50


plt.scatter(xTrain, yResult)
plt.show()


def computeTotalCost(x, y, w, b):
    totalCost = 0
    for i in range(xTrain.shape[0]):
        totalCost += ((w*x[i] + b) - y[i])**2
    totalCost/= 2*x.shape[0]
    return totalCost

print(computeTotalCost(xTrain, yResult, w,b))


def computeGradient(x,y,w,b,i):
        ypred = w*x[i] + b
        error = (ypred - y[i])
        slopeGrad = error * x[i]
        slopeInt = error


        return slopeGrad, slopeInt

def computeGradientDescent(x,y,w,b,iter, alpha):
     costHistory = []
     for i in range(iter):
          totalSlopeGrad = 0
          TotalyIntGrad = 0 


          for i in range(x.shape[0]):
            slopeGrad, slopeInt = computeGradient(x, y, w, b, i)
            totalSlopeGrad += slopeGrad
            TotalyIntGrad  += slopeInt

          #Take average of both across data set
          totalSlopeGrad /= x.shape[0]
          TotalyIntGrad /= x.shape[0]

          #Update both w and b terms 
          w = w - alpha*totalSlopeGrad
          b = b - alpha*TotalyIntGrad
          cost = computeTotalCost(x,y,w,b)
          costHistory.append(cost)
     return w, b, costHistory
iter = 1000
w, b, costHistory = computeGradientDescent(xTrain,yResult,w,b,iter, alpha=0.01)



predictions = calculatePredictions(xTrain, w, b)


plt.plot(xTrain, predictions, c="b")
plt.scatter(xTrain, yResult)
plt.show()


plt.plot(range(1,iter+1), costHistory)
plt.title("Cost value over iterations")
plt.xlabel("Num of iterations")
plt.ylabel("Cost value")
plt.show()