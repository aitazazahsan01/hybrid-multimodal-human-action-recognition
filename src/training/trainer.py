"""
Encapsulated PyTorch Trainer with Automatic Mixed Precision (AMP) and Checkpoint Support.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from ..utils.logger import setup_logger

logger = setup_logger("Trainer")


class Trainer:
    """
    Trainer engine for Multimodal Hybrid HAR model.
    """
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        self.device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=config.get("learning_rate", 1e-4)
        )
        self.scaler = GradScaler("cuda" if self.device.type == "cuda" else "cpu")

        self.epochs = config.get("epochs", 15)
        self.checkpoint_dir = config.get("checkpoint_dir", "HAR_Checkpoints")
        self.save_path = os.path.join(self.checkpoint_dir, config.get("checkpoint_name", "hybrid_har_checkpoint.pth"))
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
        self.best_acc = 0.0
        self.start_epoch = 0

    def fit(self):
        """
        Executes the main training & validation epochs loop.
        """
        logger.info(f"Starting training for {self.epochs} epochs on device: {self.device}")

        for epoch in range(self.start_epoch, self.epochs):
            self.model.train()
            running_loss, correct, total = 0.0, 0, 0

            loop = tqdm(self.train_loader, leave=True)
            for video, sensor, labels in loop:
                video = video.to(self.device)
                sensor = sensor.to(self.device)
                labels = labels.to(self.device)

                self.optimizer.zero_grad()

                if self.device.type == "cuda":
                    with autocast("cuda"):
                        outputs = self.model(video, sensor)
                        loss = self.criterion(outputs, labels)
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    outputs = self.model(video, sensor)
                    loss = self.criterion(outputs, labels)
                    loss.backward()
                    self.optimizer.step()

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                loop.set_description(f"Epoch [{epoch+1}/{self.epochs}]")
                loop.set_postfix(loss=loss.item(), acc=100.*correct/total)

            epoch_train_loss = running_loss / max(1, len(self.train_loader))
            self.history['train_loss'].append(epoch_train_loss)

            # Validation
            val_loss, val_acc = self.evaluate()
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            logger.info(f"Epoch {epoch+1} -> Train Loss: {epoch_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Accuracy: {val_acc:.2f}%")

            if val_acc > self.best_acc:
                self.best_acc = val_acc
                torch.save({
                    'epoch': epoch + 1,
                    'state_dict': self.model.state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'scaler': self.scaler.state_dict(),
                    'best_acc': self.best_acc,
                    'history': self.history
                }, self.save_path)
                logger.info(f"=> Saved new best checkpoint with accuracy {self.best_acc:.2f}% to {self.save_path}")

        return self.history

    def evaluate(self):
        self.model.eval()
        val_running_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for video, sensor, labels in self.val_loader:
                video = video.to(self.device)
                sensor = sensor.to(self.device)
                labels = labels.to(self.device)

                if self.device.type == "cuda":
                    with autocast("cuda"):
                        outputs = self.model(video, sensor)
                        v_loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(video, sensor)
                    v_loss = self.criterion(outputs, labels)

                val_running_loss += v_loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss = val_running_loss / max(1, len(self.val_loader))
        val_acc = 100. * val_correct / max(1, val_total)
        return val_loss, val_acc
