import torch
import torch.nn as nn



class SiameseLSTM(nn.Module):
    def __init__(self, input_size=6, hidden_size=64, embedding_size=128, num_layers=1, bidirectional=True):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, bidirectional=bidirectional)
        lstm_out_size = hidden_size * 2 if bidirectional else hidden_size
        self.fc = nn.Linear(lstm_out_size, embedding_size)

    def forward_once(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        last_idx = (lengths - 1).view(-1, 1).expand(-1, unpacked.size(2)).unsqueeze(1)
        out = unpacked.gather(1, last_idx).squeeze(1)
        emb = self.fc(out)
        return emb

    def forward(self, x1, x2, len1, len2):
        return self.forward_once(x1, len1), self.forward_once(x2, len2)
    
   

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin
    def forward(self, emb1, emb2, label):
        dist = torch.norm(emb1 - emb2, p=2, dim=1)
        loss = label * dist**2 + (1 - label) * torch.clamp(self.margin - dist, min=0)**2
        return loss.mean()    