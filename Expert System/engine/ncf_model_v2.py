"""
ncf_model_v2.py - Neural Collaborative Filtering (NeuMF)

الفكرة:
  user_id + recipe_id  ->  predicted rating (0-5)

  GMF branch : user_emb * recipe_emb          (element-wise product)
  MLP branch : concat(user_emb, recipe_emb) -> Dense layers
  Fusion     : concat(GMF, MLP) -> Dense(1)

المرجع: He et al., 2017 - "Neural Collaborative Filtering"
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class NCFModel(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=32, init_std=0.1):
        super().__init__()

        # كل فرع عنده embeddings خاصة فيه (هيك بالورقة الأصلية)
        self.gmf_user = nn.Embedding(num_users, embedding_dim)
        self.gmf_item = nn.Embedding(num_items, embedding_dim)
        self.mlp_user = nn.Embedding(num_users, embedding_dim)
        self.mlp_item = nn.Embedding(num_items, embedding_dim)

        # فرع MLP: الدخل 2*dim، الخرج 16
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )

        # الدمج: خرج GMF = embedding_dim، خرج MLP = 16
        self.output_layer = nn.Linear(embedding_dim + 16, 1)

        for emb in (self.gmf_user, self.gmf_item, self.mlp_user, self.mlp_item):
            nn.init.normal_(emb.weight, std=init_std)

    def forward(self, user_ids, item_ids):
        gmf = self.gmf_user(user_ids) * self.gmf_item(item_ids)          # [batch, dim]

        mlp_in = torch.cat([self.mlp_user(user_ids),
                            self.mlp_item(item_ids)], dim=1)             # [batch, 2*dim]
        mlp = self.mlp(mlp_in)                                           # [batch, 16]

        merged = torch.cat([gmf, mlp], dim=1)                            # [batch, dim+16]
        return self.output_layer(merged)                                 # [batch, 1]


class NCFRecommender:
    """واجهة سهلة: train / predict / save / load"""

    def __init__(self, num_users, num_items, embedding_dim=32, device="cpu",
                 task="rating"):
        """
        task = "rating"   -> توقّع قيمة التقييم (MSE، الخرج 0-5)
        task = "implicit" -> توقّع احتمال التفاعل (BCE، الخرج 0-1)
                             هاي صيغة ورقة NeuMF الأصلية
        """
        self.device = torch.device(device)
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.task = task
        self.model = NCFModel(num_users, num_items, embedding_dim,
                              init_std=(0.1 if task == "implicit" else 0.01)).to(self.device)
        self.is_trained = False

    def train(self, user_ids, item_ids, ratings,
              epochs=10, batch_size=256, learning_rate=0.001,
              val_split=0.1, patience=2, weight_decay=1e-5, verbose=True):

        user_ids = np.asarray(user_ids, dtype=np.int64)
        item_ids = np.asarray(item_ids, dtype=np.int64)
        ratings = np.asarray(ratings, dtype=np.float32)

        n = len(ratings)
        idx = np.random.permutation(n)
        n_val = max(1, int(n * val_split))
        val_idx, train_idx = idx[:n_val], idx[n_val:]

        def to_tensors(sel):
            return (
                torch.from_numpy(user_ids[sel]).to(self.device),
                torch.from_numpy(item_ids[sel]).to(self.device),
                torch.from_numpy(ratings[sel]).reshape(-1, 1).to(self.device),
            )

        u_tr, i_tr, r_tr = to_tensors(train_idx)
        u_va, i_va, r_va = to_tensors(val_idx)

        loader = DataLoader(TensorDataset(u_tr, i_tr, r_tr),
                            batch_size=batch_size, shuffle=True)

        # لمهمة التقييم: نبدأ من المتوسط -> تقارب أسرع
        if self.task == "rating":
            with torch.no_grad():
                self.model.output_layer.bias.fill_(float(ratings.mean()))

        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate,
                               weight_decay=weight_decay)
        criterion = (nn.BCEWithLogitsLoss() if self.task == "implicit"
                     else nn.MSELoss())

        # الخط الأساسي: شو بيصير لو توقعنا المتوسط لكل شي؟
        baseline_mse = float(((ratings[val_idx] - ratings[train_idx].mean()) ** 2).mean())
        if self.task == "implicit":
            baseline_mse = max(baseline_mse, 1e-9)

        if verbose:
            print(f"   Train: {len(train_idx):,} | Validation: {len(val_idx):,}")
            print(f"   Baseline (always predict the mean): "
                  f"val MSE {baseline_mse:.4f} | val RMSE {baseline_mse ** 0.5:.4f}")

        best_val = float("inf")
        best_state = None
        bad_epochs = 0

        for epoch in range(epochs):
            self.model.train()
            total = 0.0
            for bu, bi, br in loader:
                optimizer.zero_grad()
                loss = criterion(self.model(bu, bi), br)
                loss.backward()
                optimizer.step()
                total += loss.item()
            train_loss = total / len(loader)

            self.model.eval()
            with torch.no_grad():
                val_loss = criterion(self.model(u_va, i_va), r_va).item()

            if verbose:
                print(f"   Epoch {epoch+1}/{epochs} | "
                      f"train MSE: {train_loss:.4f} | val MSE: {val_loss:.4f} "
                      f"| val RMSE: {val_loss ** 0.5:.4f}")

            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    if verbose:
                        print(f"   Early stopping at epoch {epoch+1}")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.is_trained = True
        return {
            "val_mse": best_val,
            "val_rmse": best_val ** 0.5,
            "baseline_mse": baseline_mse,
            "baseline_rmse": baseline_mse ** 0.5,
            "improvement_pct": (1 - best_val / baseline_mse) * 100,
        }

    def predict(self, user_id, item_id):
        """تقييم متوقع لزوج واحد -> float"""
        return float(self.predict_batch([user_id], [item_id])[0])

    def predict_batch(self, user_ids, item_ids):
        """تقييمات متوقعة لعدة أزواج -> numpy array"""
        self.model.eval()
        u = torch.as_tensor(np.asarray(user_ids, dtype=np.int64)).to(self.device)
        i = torch.as_tensor(np.asarray(item_ids, dtype=np.int64)).to(self.device)
        with torch.no_grad():
            out = self.model(u, i).squeeze(-1)
            if self.task == "implicit":
                out = torch.sigmoid(out)          # احتمال التفاعل 0-1
            else:
                out = torch.clamp(out, 0.0, 5.0)  # تقييم 0-5
        return out.cpu().numpy()

    def save(self, path):
        torch.save({
            "state_dict": self.model.state_dict(),
            "num_users": self.num_users,
            "num_items": self.num_items,
            "embedding_dim": self.embedding_dim,
            "task": self.task,
        }, path)

    @classmethod
    def load(cls, path, device="cpu"):
        """يرجّع NCFRecommender جاهز بدون ما تحتاجي تعرفي الأبعاد مسبقاً"""
        ckpt = torch.load(path, map_location=device, weights_only=False)
        rec = cls(ckpt["num_users"], ckpt["num_items"],
                  ckpt["embedding_dim"], device=device,
                  task=ckpt.get("task", "rating"))
        rec.model.load_state_dict(ckpt["state_dict"])
        rec.is_trained = True
        return rec