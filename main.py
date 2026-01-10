from ultralytics import YOLO
import torch

class RecognizeCards:
    def __init__(self):
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if cuda else "cpu")
        self.deviceIndex = 0 if cuda else "cpu"
        return
    
    def train(self, data, workers=2, batch=-1, epochs=10, imgsz=640, patience=5, pretrainedModel="yolo11n.pt"):
        model = YOLO(pretrainedModel)
        model.to(self.device)
        results = model.train(data=data, device=self.deviceIndex, workers=workers, batch=batch, epochs=epochs, imgsz=imgsz, patience=patience)
        return results
    
    def validate(self, trainedModel):
        model = YOLO(trainedModel)
        model.to(self.device)
        metrics = model.val()
        return metrics

    def predict(self, trainedModel, images=[]):
        model = YOLO(trainedModel)
        model.to(self.device)
        results = model(images)
        for result in results:
            boxes = result.boxes  # Boxes object for bounding box outputs
            masks = result.masks  # Masks object for segmentation masks outputs
            keypoints = result.keypoints  # Keypoints object for pose outputs
            probs = result.probs  # Probs object for classification outputs
            obb = result.obb  # Oriented boxes object for OBB outputs
            result.show()  # display to screen
            # result.save(filename="result.jpg")  # save to disk
        return
    
    def export(self, trainedModel, format="saved_model"):
        model = YOLO(trainedModel)
        model.to(self.device)
        model.export(format=format)
        return


if __name__ == "__main__":
    recognizeCards = RecognizeCards()
    # recognizeCards.train(data="datasets/data.yaml")
    # recognizeCards.validate(trainedModel="runs/detect/train/weights/best.pt")
    # recognizeCards.predict(trainedModel="runs/detect/train/weights/best.pt", images=["1.jpg"])
    recognizeCards.export(trainedModel="runs/detect/train/weights/best.pt")