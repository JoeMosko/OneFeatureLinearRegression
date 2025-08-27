from main import *


def main():
    userExperience = int(input("How many years have you worked?"))
    prediction = w*userExperience + b
    print(f"The linear regression model predicts that you make {prediction} dollars a year")

main()