import torch
import pandas 
from sklearn.datasets import fetch_kddcup99
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def prepareData():
    print("GETTING DATASET")
    data = fetch_kddcup99(percent10=False, as_frame=True) # download network traffic dataset
    dataFrame = data.frame

    rawLabels = dataFrame["labels"]
    labels = []

    for label in rawLabels:
        if label == b"normal.":
            labels.append(0) # safe (normal traffic)
        else:
            labels.append(1) # attack (dos, port scanning, etcc...)

    # remove answers so the ai doesnt see answers during test (NO CHEATING!!!)

    features = dataFrame.drop(columns=["labels"])
    # turn colums like tcp, udp into 0/1 colums (protocol="tcp"->protocol=1)
    textCols = ["protocol_type", "service", "flag"]
    features = pandas.get_dummies(features, columns=textCols)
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
    
