import torch
import torch.nn as nn
import tiktoken, os
from torch.utils.data import Dataset, DataLoader
import time
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5 #Avoid division by 0.

        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self,x):
        # Calculate mean, variance, and then normalized data points.
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, correction=0)
        norm_x = (x-mean)/torch.sqrt(var+self.eps)
        return self.scale * norm_x + self.shift


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4*cfg["emb_dim"]), # Expansion
            nn.GELU(approximate="tanh"), # Activation
            nn.Linear(4*cfg["emb_dim"], cfg["emb_dim"]) # Contraction
        )
    def forward(self,x):
        return self.layers(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads # Integer division, so that the head_dim is a integer.
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out) # Linear layer to combine head inputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal = 1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x) # Shape: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Split the matrix for multihead attention
        # Unroll the last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention (self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3) # Dot product for each head
        # (b, num_heads, num_tokens, num_tokens)

        # Mask, softmax and dropout
        attn_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1,2)

        # Combine heads, where d_out = num_heads * head_dim
        # (b, num_tokens, d_out)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in = cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Residual connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)             # (batch_size, num_tokens, emb_size)
        x = self.drop_shortcut(x)
        x = x + shortcut            # Add the original input back

        # Residual connection for feedforward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.01)
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        # creates a sequential stack of TransformerBlock modules equal to the number of layers specified in cfg.
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False) # No bias
        # Projects the transformer's output into the vocabulary space of the tokenizer to generate logits for each token in the vocabulary.
        self.out_head.weight = self.tok_emb.weight # Weight tying, input Embedding and Output Head will maintain a same weight

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate_text_simple(model, idx, max_new_tokens, context_size):
    eos_id = 50256
    for _ in range(max_new_tokens):
        # Crop current context if it exceeds the supported context size
        idx_cond = idx[:, -context_size:]
        # Select all rows (batches), slice columns (tokens) from end to cound backwards.

        # Get the predictions
        with torch.no_grad(): # The model won't need to update parameters during inference
            logits = model(idx_cond) # shape (batch, num_tokens, vocab_size)

        # Focus only on the last time step
        # Shape contverted to: (batch, vocab_size)
        logits = logits[:, -1, :]
        # Keep all batches; selects only the last position in the sequence; keeps the entire vocabulary

        # Get the idx of the vocab entry with the highest probability value
        # aka greedy selection
        idx_next = torch.argmax(logits, dim=-1, keepdim=True) # shape (batch, 1)

        if idx_next.item() == eos_id:
            break
        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1) # (batch, n_tokens+1)

    return idx

def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None):
    eos_id = 50256
    # For-loop is the same as before: Get logits and only focus on the last time step
    for _ in range (max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # New: Filter logits with top_k sampling
        if top_k is not None:
            # Keep only top_k values
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float("-inf")).to(logits.device),
                logits
            )

        # New: Apply temperature scaling
        if temperature > 0.0:
            logits = logits / temperature

            #Apply softmax to get probabilities
            probs = torch.softmax(logits, dim=-1) # (batch_size, context_len)

            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (batch_size, 1)

        # Otherwise same as before: get index of the vocab entry wit hthe highest logits value
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True) # (batch_size, 1)

        if idx_next == eos_id: #Stop generating early if end-of-sequence token is encountered and eos_id is specified
            break

        #Same: append sampled index to the running sequence
        idx =torch.cat((idx, idx_next), dim=-1) # (batch_size, num_tokens+1)
    return idx

def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # add batch dimension
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flat.tolist())


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # Tokenize the entire text
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        # Use a sliding window to chunk the book into overlapping sequences of max_length
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader(txt, batch_size, max_length, 
                         stride, shuffle=True, drop_last=True,
                         num_workers=0):

    # Initialize the tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # Create dataset
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
        # Avoid division by zero
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # Ensure num_batches (if specified) is less than actual batch number the length of the dataloader.
        num_batches = min(num_batches, len(data_loader))
    
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
            # item() to significantly reduce memory footprint (tensor -> float)
        else:
            break
    return total_loss / num_batches


def check_training_data(file_path):
    tokenizer = tiktoken.get_encoding('gpt2')

    if not os.path.exists(file_path):
        print(f"Cannot find the dataset {file_path}")
    else:
        with open(file_path, "r") as file:
            text_data = file.read()

    total_characters = len(text_data)
    total_tokens = len(tokenizer.encode(text_data, allowed_special={'<|endoftext|>'}))

    print("Characters:", total_characters)
    print("Tokens:", total_tokens)
    return text_data


def prepare_and_inspect_dataloaders(text_data, train_ratio, 
                                    batch_size):
    split_idx = int(train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]


    train_loader = create_dataloader(
        train_data,
        batch_size=batch_size,
        max_length=GPT_CONFIG["context_length"],
        stride=GPT_CONFIG["context_length"],
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader(
        val_data,
        batch_size=2,
        max_length=GPT_CONFIG["context_length"],
        stride=GPT_CONFIG["context_length"],
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    print("Number of training samples:", len(train_loader.dataset))
    print("Number of validation samples:", len(val_loader.dataset))
    print("Number of training batches:", len(train_loader))
    print("Number of validation batche:", len(val_loader))

    if len(train_loader) == 0:
        raise ValueError(
            "Validation set has no full batches, please reduce context_length, "
            "reduce batch_size, or increase training data"
        )

    if len(val_loader) == 0:
        raise ValueError(
            "Validation set has no full samples, please reduce context_length, "
            "or increase validation data"
        )


    print("Train loader shape:")
    for x, y in train_loader:
        print(f"Input shape: {x.shape}, Output shape: {y.shape}")
        break

    print("\nValidation loader shape:")
    for x, y in val_loader:
        print(f"Input shape: {x.shape}, Output shape: {y.shape}")
        break

    train_tokens = 0
    for input_batch, target_batch in train_loader:
        train_tokens += input_batch.numel()

    val_tokens = 0
    for input_batch, target_batch in val_loader:
        val_tokens += input_batch.numel()

    print("Training tokens:", train_tokens)
    print("Validation tokens:", val_tokens)
    print("All tokens:", train_tokens + val_tokens)

    return train_loader, val_loader


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text)
    model.train()


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer, early_stopping):
    if eval_freq < 1:
        raise ValueError("eval_freq must be >= 1")
    if num_epochs < 1 or len(train_loader) == 0:
        raise ValueError("num_epochs and len(train_loader) must be >= 1")

    best_val_loss = float("inf")
    best_epoch = 0
    patience = 5
    counter = 0
    stop_training = False

    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, 0

    for epoch in range(num_epochs):
        model.train()

        for batch_idx, (input_batch, target_batch) in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)

            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()

            tokens_seen += input_batch.numel()
            global_step += 1

            is_final_step = (
                epoch == num_epochs - 1
                and batch_idx == len(train_loader) - 1
            )

            if global_step % eval_freq == 0 or is_final_step:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )

                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)

                print(
                    f"Epoch {epoch + 1}/{num_epochs} | "
                    f"Step {global_step:06d} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Validation Loss: {val_loss:.4f}"
                )

                if early_stopping:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_epoch = epoch + 1
                        counter = 0

                        torch.save(
                            {
                                "model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "config": dict(GPT_CONFIG),
                                "epoch": best_epoch,
                                "global_step": global_step,
                                "val_loss": best_val_loss,
                            },
                            "best_model.pth"
                        )
                    else:
                        counter += 1

                    if counter >= patience:
                        print(
                            f"Early stopping at epoch {epoch + 1}, "
                            f"step {global_step}"
                        )
                        stop_training = True
                        break

        generate_and_print_sample(
            model, tokenizer, device, start_context
        )

        if stop_training:
            break

    if early_stopping:
        print(f"Best epoch: {best_epoch}")
        print(f"Best validation loss: {best_val_loss:.4f}")

    return train_losses, val_losses, track_tokens_seen, epoch


def start_training(model, train_loader, val_loader, optimizer, device, tokenizer, num_epochs, eval_freq, eval_iter):
    start_time = time.time()

    model.to(device)
    '''
    for group in optimizer.param_groups:
        group["lr"] = 0.00005
    '''

    train_losses, val_losses, tokens_seen, final_epoch = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=eval_freq, eval_iter=eval_iter,
        start_context='Every effort moves you', tokenizer=tokenizer,early_stopping=False
    )


    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    return train_losses, val_losses, tokens_seen, final_epoch


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, eval_freq):
    fig, ax1 = plt.subplots(figsize=(5,3))

    # Plot training and validation loss against epochs
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel(f"Steps (*{eval_freq})")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True)) # Only show integer labels on x-axis

    # Create a second x-axis for tokens seen
    ax2 = ax1.twiny() # Sharing the same y-axis as ax1
    ax2.plot(tokens_seen, train_losses, alpha=0) # Invisible plot for aligning ticks
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout() # Adjust layout to make room
    plt.show()

def try_model(input, new_tokens, temperature, model, tokenizer):
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(input, tokenizer),
        max_new_tokens=new_tokens,
        context_size=GPT_CONFIG["context_length"],
        top_k=25,
        temperature=temperature
    )

    print("Output text:")
    print(token_ids_to_text(token_ids, tokenizer))

def save_model(choice, model, optimizer, config):
    if choice.lower().strip() == "y":
        model_name = input("Model Name:").strip()

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": dict(config),
            },
            f"{model_name}.pth"
        )

        print(f"Saved: {model_name}.pth")



def start_a_training_process():
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Note:
    # Uncommenting the following lines will allow the code to run on Apple Silicon chips, if applicable,
    # which is approximately 2x faster than on an Apple CPU (as measured on an M3 MacBook Air).
    # However, the resulting loss values may be slightly different.

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available(): # Apple Silicon (M series chip) Metal Performance Shader
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using {device} device.")

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG)
    model.to(device) # no assignment model = model.to(device) necessary for nn.Module classes

    tokenizer = tiktoken.get_encoding('gpt2')

    text_data = check_training_data('TinyStories.txt')
    train_loader, val_loader = prepare_and_inspect_dataloaders(text_data, train_ratio=0.8, batch_size=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)

    train_losses, val_losses, tokens_seen, final_epoch = start_training(model, train_loader, val_loader, optimizer, device, tokenizer, 
                                                                        num_epochs=1, eval_freq=100, eval_iter=10)

    epochs_tensor = torch.arange(1, len(train_losses) + 1)
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, eval_freq=100)

    model.to('cpu')

    print("Trained model output:")
    try_model("Every effort moves", new_tokens=150, temperature=0.7, model=model, tokenizer=tokenizer)

    whether_save = input(f'Save the final model?')
    save_model(whether_save, model, optimizer, GPT_CONFIG)

def read_pretrained_model_weights(model_name, device):
    checkpoint = torch.load(
    model_name,
    map_location=device,
    weights_only=True
    )

    torch.manual_seed(123)
    model = GPTModel(checkpoint["config"]).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Change learning rate if you want
    '''for group in optimizer.param_groups:
        group["lr"] = 0.00005'''



GPT_CONFIGS = {
    "Tiny": {
        "emb_dim": 192,
        "n_layers": 4,
        "n_heads": 4
    },
    "Mini": {
        "emb_dim": 384,
        "n_layers": 6,
        "n_heads": 6
    },   
    "124M": {
        "emb_dim": 768,
        "n_layers": 12,
        "n_heads": 12
    },
    "355M": {
        "emb_dim": 1024,
        "n_layers": 24,
        "n_heads": 16
    },
    "774M": {
        "emb_dim": 1280,
        "n_layers": 36,
        "n_heads": 20
    },
    "1558M": {
        "emb_dim": 1600,
        "n_layers": 48,
        "n_heads": 25
    }
}

# Select model. You can always define your own model weights
model_size = "Mini"

GPT_CONFIG = {
    "context_length": 1024,
    "vocab_size": 50257,
    "drop_rate": 0.1,
    "qkv_bias": False,
    **GPT_CONFIGS[model_size]
}


def main():
    # Specify your intended things to do.
    # start_a_training_process() or read_pretrained_model_weights() or generate()
    start_a_training_process()
    pass

if __name__ == '__main__':
    main()