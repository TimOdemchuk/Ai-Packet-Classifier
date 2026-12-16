import torch
import pandas 
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def prepareData():
    print("GETTING DATASET")
    dataFrame = load_dataset("Mireu-Lab/UNSW-NB15", split="train").to_pandas()

    labels = dataFrame["label"].tolist() # we will make 0 (normal) and 1 (attack)
    features = dataFrame.drop(columns=["id", "label", "attack_cat"], errors="ignore") # hide the label and attack_cat so ai doesnt see the answers
    features = pandas.get_dummies(features) # convert text columns to 0/1 columns
    features = features.astype(float)

    # we will split 80% study data and 20% quiz like to test if the ai leanrs and not just memorise
    trainX, testX, trainY, testY = train_test_split(features,labels,test_size=0.2,random_state=42, ) # so we make sure it shuffles the same way everytime

    # balance all numbers around 0 (so big bytes dont drown out small numbers)
    scaler = StandardScaler()
    trainX = scaler.fit_transform(trainX) # learn average from data
    testX = scaler.transform(testX) # scale quiz with data using average

    # convert all tables to tensors (float32 for input and long for whole numbers ) for answer
    trainX = torch.tensor(trainX, dtype=torch.float32)
    testX = torch.tensor(testX, dtype=torch.float32)
    trainY = torch.tensor(trainY,dtype=torch.long)
    testY = torch.tensor(testY,dtype=torch.long)

    return trainX, testX, trainY, testY
    
