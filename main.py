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

    trainModel(model, optimizer, trainX, trainY, testX, testY, passes=450)

    # small quiz for us to test 
    model.eval()
    print("\n--- SAMPLE PACKETS ---")

    tests = 20
    correctAnswers = 0

    for i in range(tests):
        # Pick 1 random packet index from testX
        idx = torch.randint(0, len(testX), (1,)).item()
        packet = testX[idx:idx +1]
        realAnswer = testY[idx].item()

        # Ask the AI to guess 
        with torch.no_grad():
            guess = torch.argmax(model(packet), dim=1).item()

        guessText = "ATTACK" if guess == 1 else "Normal"
        realText = "ATTACK" if realAnswer == 1 else "Normal"

        if guess == realAnswer:
            correctAnswers +=1
        print(f"Packet {i+1} | AI Guess: {guessText} | Real Answer: {realText}")

    print(f"QUIZ COMPLETE: {correctAnswers}/{tests} ")
if __name__ == "__main__":
    main()