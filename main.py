import torch
from src.data import prepareData
from src.model import packetClassifier
from src.train import trainModel

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu" # device
    trainX, testX, trainY, testY = prepareData() # get network traffic dataset

    # check how much input columns there is and each packet has
    inputSize = trainX.shape[1]

    # send the data to the device
    trainX = trainX.to(device)
    testX = testX.to(device)
    trainY = trainY.to(device)
    testY = testY.to(device)

    # build the neural network and optimize
    model = packetClassifier(inputSize).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    trainModel(model, optimizer, trainX, trainY, testX, testY, passes=30)
    
if __name__ == "__main__":
    main()