import torch
from torch.utils.data import DataLoader

from config import Config


config = Config()


class Trainer:
    """Tipo 模型的基础训练循环。"""

    def __init__(self, model):
        self._model = model
        self.device = torch.device(
            f"cuda:{config.device_id}"
            if config.use_cuda and torch.cuda.is_available()
            else "cpu"
        )
        self._model.to(self.device)
        self._optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=config.lr,
            weight_decay=config.l2_regularization,
        )
        self._loss_func = torch.nn.CrossEntropyLoss()

    def _train_single_batch(self, inputs, labels):
        self._optimizer.zero_grad()
        predictions = self._model(inputs)
        loss = self._loss_func(predictions, labels.long())
        loss.backward()
        self._optimizer.step()
        return loss.item(), predictions

    def _train_an_epoch(self, train_loader, epoch_id, train_loss):
        self._model.train()
        total_loss = 0.0
        batch_count = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            loss, _ = self._train_single_batch(inputs, labels)
            total_loss += loss
            batch_count += 1

        if batch_count == 0:
            raise ValueError("训练集没有产生 batch，请检查样本数和 batch_size")

        average_loss = total_loss / batch_count
        print(f"Training Epoch: {epoch_id}, loss: {average_loss:f}")
        train_loss.append(average_loss)

    def train(self, train_dataset):
        train_loss = []
        for epoch in range(config.num_epoch):
            print("-" * 20 + f" Epoch {epoch} starts " + "-" * 20)
            data_loader = DataLoader(
                dataset=train_dataset,
                batch_size=config.batch_size,
                shuffle=True,
            )
            self._train_an_epoch(data_loader, epoch, train_loss)
        return train_loss

    def use_cuda(self):
        """兼容旧调用；设备已经在初始化时确定。"""
        if config.use_cuda and not torch.cuda.is_available():
            print("CUDA 不可用，训练将使用 CPU")
        self._model.to(self.device)

    def save(self, model_name):
        torch.save(self._model.state_dict(), model_name)
