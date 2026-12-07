
from torch import nn
from emg2qwerty.lightning import TDSConvCTCModule


class CNNLSTMEncoder(nn.Module):
    def __init__(self, num_features, hidden_size=128):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(num_features, 256, 5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Conv1d(256, 256, 5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=0.2
        )

        self.projection = nn.Linear(
            hidden_size * 2, num_features
        )

    def forward(self, x):
        x = x.permute(1, 2, 0)
        x = self.cnn(x)
        x = x.permute(2, 0, 1)
        x, _ = self.lstm(x)
        return self.projection(x)


class CNNLSTMCTCModule(TDSConvCTCModule):
    def __init__(
        self,
        in_features,
        mlp_features,
        optimizer,
        lr_scheduler,
        decoder,
        hidden_size=128
    ):
        super().__init__(
            in_features=in_features,
            mlp_features=mlp_features,
            block_channels=[24, 24, 24, 24],
            kernel_width=32,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            decoder=decoder
        )

        self.model[3] = CNNLSTMEncoder(
            num_features=2 * mlp_features[-1],
            hidden_size=hidden_size
        )

        self.hparams.pop("block_channels", None)
        self.hparams.pop("kernel_width", None)
        self.save_hyperparameters()
