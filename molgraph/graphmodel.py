"""MV-KAN model: multi-view encoders, Fourier-KAN readout and alignment."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import GRUCell, Linear
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool
from torch_geometric.nn.conv import GATv2Conv

from molgraph.dataset import constructReducedGraph, generateReducedGraphDict
from molgraph.fourier_alignment import CrossViewAttention, ViewProjector
from molgraph.fourier_kan import KANLinear
from molgraph.gineconv import GINEConv
from molgraph.substructurevocab import Tokenizer


def reset_weights(module: nn.Module) -> None:
    """Reset parameters of child modules after model construction."""
    for child in module.children():
        if hasattr(child, "reset_parameters"):
            child.reset_parameters()


def load_model(args, fold_number: int = 0):
    """Build an MV-KAN model for one CV fold."""
    reduced = list(args.reduced) if not isinstance(args.reduced, str) else (
        [args.reduced] if args.reduced else []
    )
    if args.schema == "A":
        reduced = []

    setting_param = {
        "file": args.file,
        "model": args.model,
        "schema": args.schema,
        "reduced": reduced,
        "batch_normalize": args.batch_normalize,
        "device": args.device,
        "dropout": args.dropout,
        "use_kan_readout": args.use_kan_readout,
        "kan_grid_size": args.kan_grid_size,
        "kan_readout_norm": args.kan_readout_norm,
        "kan_freq_scale": args.kan_freq_scale,
        "kan_adaptive_freq": args.kan_adaptive_freq,
        "kan_input_norm": args.kan_input_norm,
        "kan_readout_residual": args.kan_readout_residual,
        "align_mode": args.align_mode,
        "align_dim": args.align_dim or args.mol_embedding,
        "use_cross_attention": args.use_cross_attention,
        "align_heads": args.align_heads,
    }

    setting_param["dict_reducedgraph"] = {}
    if args.schema in ["R", "R_0", "R_N", "AR", "AR_0", "AR_N"]:
        for view in reduced:
            vocab_file = (
                f"{args.file}_{fold_number}" if view == "substructure" else None
            )
            setting_param["dict_reducedgraph"][view] = generateReducedGraphDict(
                args.file, view, vocab_file=vocab_file
            )

    num_features = {
        "atom": {"node": 79, "edge": 10},
        "junctiontree": {"node": 83, "edge": 6},
        "cluster": {"node": 83, "edge": 6},
        "functional": {"node": 115, "edge": 20},
        "pharmacophore": {"node": 6, "edge": 3},
        "substructure": {"node": 1024, "edge": 14},
    }
    feature_graph_param = {
        "node_graph_in_lin": num_features["atom"]["node"],
        "node_graph_out_lin": args.in_channels,
        "edge_graph_in_lin": num_features["atom"]["edge"],
        "edge_graph_out_lin": args.edge_dim,
    }

    feature_reduced_param = {}
    for view in reduced:
        if args.schema in ["R", "R_0"]:
            node_dim = num_features[view]["node"]
            if args.schema == "R_0":
                node_dim += num_features["atom"]["node"]
        elif args.schema == "R_N":
            node_dim = num_features[view]["node"]
        elif args.schema == "AR_N":
            node_dim = args.out_channels + num_features[view]["node"]
        else:  # AR / AR_0
            node_dim = num_features[view]["node"]
            if args.schema == "AR_0":
                node_dim += num_features["atom"]["node"]
        feature_reduced_param[view] = {
            "node_reduced_in_lin": node_dim,
            "node_reduced_out_lin": args.in_channels,
            "edge_reduced_in_lin": num_features[view]["edge"],
            "edge_reduced_out_lin": args.edge_dim,
        }

    graph_param = {
        "in_channels": args.in_channels,
        "hidden_channels": args.hidden_channels,
        "out_channels": args.out_channels,
        "num_layers": args.num_layers,
        "in_lin": args.out_channels,
        "out_lin": args.mol_embedding,
        "num_layers_self": args.num_layers_self,
        "edge_dim": args.edge_dim,
        "heads": args.heads,
    }
    reduced_param = {
        view: {
            "in_channels": args.in_channels,
            "hidden_channels": args.hidden_channels,
            "out_channels": args.out_channels,
            "num_layers": args.num_layers_reduced,
            "in_lin": args.out_channels,
            "out_lin": args.mol_embedding,
            "num_layers_self": args.num_layers_self_reduced,
            "edge_dim": args.edge_dim,
            "heads": args.heads,
        }
        for view in reduced
    }

    view_dims = {}
    if args.schema in ["A", "AR", "AR_0", "AR_N"]:
        view_dims["atom"] = graph_param["out_lin"]
    for view in reduced:
        view_dims[view] = reduced_param[view]["out_lin"]

    linear_param = {
        "out_lin": (
            (args.align_dim or args.mol_embedding)
            if args.align_mode != "none"
            else sum(view_dims.values())
        ),
        "classification": args.class_number,
        "batch_normalize": args.batch_normalize,
        "dropout": args.dropout,
    }

    model = GNN_Combine(
        setting_param,
        feature_graph_param,
        feature_reduced_param,
        graph_param,
        reduced_param,
        linear_param,
        view_dims,
    )
    model.apply(reset_weights)
    return model


class GNN_Combine(nn.Module):
    def __init__(
        self,
        setting_param,
        feature_graph_param,
        feature_reduced_param,
        graph_param,
        reduced_param,
        linear_param,
        view_dims,
    ):
        super().__init__()
        self.file = setting_param["file"]
        self.schema = setting_param["schema"]
        self.reduced = list(setting_param["reduced"])
        self.device = setting_param["device"]
        self.dropout = setting_param["dropout"]
        self.encode_atom = self.schema in [
            "A", "R_N", "AR", "AR_0", "AR_N",
        ]
        output_atom = self.schema in ["A", "AR", "AR_0", "AR_N"]
        self.view_names = (["atom"] if output_atom else []) + self.reduced
        self.align_mode = setting_param["align_mode"]

        if self.encode_atom:
            self.node_feature_graph = NodeLinear(
                setting_param,
                feature_graph_param["node_graph_in_lin"],
                feature_graph_param["node_graph_out_lin"],
            )
            self.edge_feature_graph = EdgeLinear(
                setting_param,
                feature_graph_param["edge_graph_in_lin"],
                feature_graph_param["edge_graph_out_lin"],
            )
            self.GNN_Graph = GNN_Graph(
                setting_param,
                graph_param["in_channels"],
                graph_param["hidden_channels"],
                graph_param["out_channels"],
                graph_param["num_layers"],
                graph_param["in_lin"],
                graph_param["out_lin"],
                graph_param["num_layers_self"],
                edge_dim=graph_param["edge_dim"],
                heads=graph_param["heads"],
            )

        if self.schema in ["R", "R_0", "R_N", "AR", "AR_0", "AR_N"] and self.reduced:
            self.dict_reducedgraph = {}
            self.node_feature_reduced = nn.ModuleDict()
            self.edge_feature_reduced = nn.ModuleDict()
            self.GNN_Reduced = nn.ModuleDict()
            for view in self.reduced:
                self.dict_reducedgraph[view] = setting_param["dict_reducedgraph"][view]
                self.node_feature_reduced[view] = NodeLinear(
                    setting_param,
                    feature_reduced_param[view]["node_reduced_in_lin"],
                    feature_reduced_param[view]["node_reduced_out_lin"],
                )
                self.edge_feature_reduced[view] = EdgeLinear(
                    setting_param,
                    feature_reduced_param[view]["edge_reduced_in_lin"],
                    feature_reduced_param[view]["edge_reduced_out_lin"],
                )
                self.GNN_Reduced[view] = GNN_Reduced(
                    setting_param,
                    reduced_param[view]["in_channels"],
                    reduced_param[view]["hidden_channels"],
                    reduced_param[view]["out_channels"],
                    reduced_param[view]["num_layers"],
                    reduced_param[view]["in_lin"],
                    reduced_param[view]["out_lin"],
                    reduced_param[view]["num_layers_self"],
                    edge_dim=reduced_param[view]["edge_dim"],
                    heads=reduced_param[view]["heads"],
                )

        if self.schema in ["R_0", "AR_0"]:
            self.seen_collection = {
                view: {} for view in self.reduced
            }

        if self.schema == "R_N":
            self.pool_features = nn.ModuleDict()
            self.pool_layer = {}
            self.pool_conv = nn.ModuleDict()
            self.pool_bn = nn.ModuleDict()
            self.pool_gru = nn.ModuleDict()
            for view in self.reduced:
                self.pool_features[view] = Linear(
                    feature_reduced_param[view]["node_reduced_out_lin"],
                    graph_param["out_channels"],
                )
                self.pool_layer[view] = graph_param["num_layers_self"]
                self.pool_conv[view] = GATv2Conv(
                    graph_param["out_channels"],
                    graph_param["out_channels"],
                    add_self_loops=False,
                )
                self.pool_bn[view] = nn.BatchNorm1d(graph_param["out_channels"])
                self.pool_gru[view] = GRUCell(
                    graph_param["out_channels"], graph_param["out_channels"]
                )

        self.classification = ClassificationLayer(linear_param)
        self.all_mol_embedding = {}
        self.all_mol_attention = {}

        if self.align_mode != "none":
            if not self.view_names:
                raise ValueError("alignment requires at least one view")
            self.projectors = nn.ModuleDict(
                {
                    view: ViewProjector(
                        self.align_mode,
                        view_dims[view],
                        setting_param["align_dim"],
                        grid_size=setting_param["kan_grid_size"],
                        freq_scale=setting_param["kan_freq_scale"],
                        adaptive_freq=setting_param["kan_adaptive_freq"],
                        input_norm=setting_param["kan_input_norm"],
                        dropout=setting_param["dropout"],
                    )
                    for view in self.view_names
                }
            )
            self.cross_view = (
                CrossViewAttention(
                    setting_param["align_dim"],
                    setting_param["align_heads"],
                    dropout=setting_param["dropout"],
                )
                if setting_param["use_cross_attention"]
                and len(self.view_names) > 1
                else None
            )

    def generateReduced_pooling(self, view, data, graph, batch, fold_number=0):
        with torch.no_grad():
            sub_reduced = []
            batch_list = np.bincount(batch.cpu())
            graph_list = torch.split(graph, batch_list.tolist())
            for smiles, y, graphlist in zip(data.smiles, data.y, graph_list):
                if self.schema in ["R_0", "AR_0"] and smiles in self.seen_collection[view]:
                    sub_reduced.append(copy.copy(self.seen_collection[view][smiles]))
                    continue
                if smiles in self.dict_reducedgraph[view]:
                    reduced_graph, cliques = self.dict_reducedgraph[view][smiles]
                else:
                    tokenizer = None
                    if view == "substructure":
                        tokenizer = Tokenizer(
                            f"vocab/{self.file}_{fold_number}.txt"
                        )
                    reduced_graph, cliques = constructReducedGraph(
                        view, smiles, y, tokenizer
                    )
                if reduced_graph is None:
                    raise RuntimeError(f"Failed to construct reduced graph: {smiles}")

                data_r = copy.copy(reduced_graph)
                x_r_new = torch.empty(
                    0, device=self.device, dtype=reduced_graph.x_r.dtype
                )
                for feature, clique in zip(data_r.x_r, cliques):
                    indices = torch.tensor(clique, device=self.device)
                    selected = torch.index_select(graphlist, 0, indices)
                    reduced_sum = torch.sum(selected, 0, True)
                    new_feature = torch.cat(
                        (feature.to(self.device).unsqueeze(0), reduced_sum), dim=-1
                    )
                    x_r_new = torch.cat((x_r_new, new_feature), dim=0)
                    if self.schema == "AR_N":
                        pooling_src, pooling_dst = [], []
                        for i, clique_indices in enumerate(cliques):
                            pooling_src.extend(clique_indices)
                            pooling_dst.extend([i] * len(clique_indices))
                        data_r.pooling_index = torch.tensor(
                            [pooling_src, pooling_dst], device=self.device
                        ).long()
                data_r.x_r = x_r_new
                sub_reduced.append(data_r)
                if self.schema in ["R_0", "AR_0"]:
                    self.seen_collection[view][smiles] = data_r

            loader = DataLoader(
                sub_reduced,
                batch_size=len(data.smiles),
                shuffle=False,
                follow_batch=["x_r"],
            )
            data_r = next(iter(loader)).to(self.device)
            data_r.x_r = data_r.x_r.float()
            if hasattr(data_r, "edge_attr_r") and data_r.edge_attr_r is not None:
                data_r.edge_attr_r = data_r.edge_attr_r.float()
            if data_r.edge_attr_r.shape[0] == 0:
                data_r.edge_index_r = torch.tensor(
                    [[0], [0]], dtype=torch.long, device=self.device
                )
            return data_r

    def generateReduced_only(self, view, data, fold_number=0):
        with torch.no_grad():
            sub = []
            for smiles, y in zip(data.smiles, data.y):
                if smiles in self.dict_reducedgraph[view]:
                    reduced_graph, cliques = self.dict_reducedgraph[view][smiles]
                else:
                    tokenizer = None
                    if view == "substructure":
                        tokenizer = Tokenizer(
                            f"vocab/{self.file}_{fold_number}.txt"
                        )
                    reduced_graph, cliques = constructReducedGraph(
                        view, smiles, y, tokenizer
                    )
                if reduced_graph is None:
                    raise RuntimeError(f"Failed to construct reduced graph: {smiles}")
                data_r = copy.copy(reduced_graph)
                if self.schema in ["R_N", "AR_N"]:
                    pooling_src, pooling_dst = [], []
                    for i, clique_indices in enumerate(cliques):
                        pooling_src.extend(clique_indices)
                        pooling_dst.extend([i] * len(clique_indices))
                    data_r.pooling_index = torch.tensor(
                        [pooling_src, pooling_dst], device=self.device
                    ).long()
                sub.append(data_r)

            loader = DataLoader(
                sub,
                batch_size=len(data.smiles),
                shuffle=False,
                follow_batch=["x_r"],
            )
            data_r = next(iter(loader)).to(self.device)
            data_r.x_r = data_r.x_r.float()
            if hasattr(data_r, "edge_attr_r") and data_r.edge_attr_r is not None:
                data_r.edge_attr_r = data_r.edge_attr_r.float()
            if data_r.edge_attr_r.shape[0] == 0:
                data_r.edge_index_r = torch.tensor(
                    [[0], [0]], dtype=torch.long, device=self.device
                )
            return data_r

    def forward(
        self,
        data,
        return_attention_weights: bool = False,
        fold_number: int = 0,
        return_aux: bool = False,
    ):
        if hasattr(data, "x_g") and data.x_g is not None:
            data.x_g = data.x_g.float()
        if hasattr(data, "edge_attr_g") and data.edge_attr_g is not None:
            data.edge_attr_g = data.edge_attr_g.float()

        x_g_original = copy.copy(data.x_g) if hasattr(data, "x_g") else None
        if self.encode_atom:
            data.x_g = self.node_feature_graph(data.x_g)
            data.edge_attr_g = self.edge_feature_graph(data.edge_attr_g)
            graph_x, attention_g = self.GNN_Graph(data, data.x_g_batch)
            if "atom" in self.view_names:
                self.all_mol_embedding["atom"] = graph_x
                self.all_mol_attention["atom"] = attention_g

        for view in self.reduced:
            if self.schema in ["R", "AR", "R_N"]:
                data_r = self.generateReduced_only(
                    view, data, fold_number=fold_number
                )
            elif self.schema == "AR_N":
                data_r = self.generateReduced_pooling(
                    view,
                    data,
                    self.GNN_Graph.final_conv_acts,
                    data.x_g_batch,
                    fold_number=fold_number,
                )
            elif self.schema in ["R_0", "AR_0"]:
                data_r = self.generateReduced_pooling(
                    view,
                    data,
                    x_g_original,
                    data.x_g_batch,
                    fold_number=fold_number,
                )
            else:
                raise ValueError(f"Unsupported schema: {self.schema}")

            if self.schema == "R_N":
                data_r.x_r = self.node_feature_reduced[view](data_r.x_r)
                data_r.edge_attr_r = self.edge_feature_reduced[view](data_r.edge_attr_r)
                pooled = self.pool_features[view](data_r.x_r)
                edge_index = data_r.pooling_index.long()
                for _ in range(self.pool_layer[view]):
                    h = self.pool_conv[view](
                        (self.GNN_Graph.final_conv_acts, pooled), edge_index
                    )
                    if h.size(0) != 1 or not self.training:
                        h = self.pool_bn[view](h)
                    h = F.elu_(h)
                    h = F.dropout(h, p=self.dropout, training=self.training)
                    pooled = self.pool_gru[view](h, pooled)
                    pooled = F.leaky_relu(pooled)
                data_r.x_r = pooled
                reduced_x, attention_r = self.GNN_Reduced[view](
                    data_r, data_r.x_r_batch
                )
            else:
                data_r.x_r = self.node_feature_reduced[view](data_r.x_r)
                data_r.edge_attr_r = self.edge_feature_reduced[view](data_r.edge_attr_r)
                reduced_x, attention_r = self.GNN_Reduced[view](
                    data_r, data_r.x_r_batch
                )

            self.all_mol_embedding[view] = reduced_x
            self.all_mol_attention[view] = attention_r

        aux = {}
        if self.align_mode == "none":
            x = torch.cat(
                [self.all_mol_embedding[view] for view in self.view_names], dim=1
            )
        else:
            projected = torch.stack(
                [
                    self.projectors[view](self.all_mol_embedding[view])
                    for view in self.view_names
                ],
                dim=1,
            )
            tokens = projected
            attn_weights = None
            if self.cross_view is not None:
                tokens, attn_weights = self.cross_view(projected)
            x = tokens.mean(dim=1)
            aux = {
                "projected_tokens": projected,
                "tokens": tokens,
                "cross_view_attn": attn_weights,
                "view_names": self.view_names,
            }

        logits = self.classification(x)
        if return_aux:
            return logits, aux
        if return_attention_weights:
            return logits, self.all_mol_attention
        return logits


class NodeLinear(nn.Module):
    def __init__(self, setting_param, in_lin, out_lin):
        super().__init__()
        self.lin1 = Linear(in_lin, out_lin)
        self.batch_normalize = setting_param["batch_normalize"]
        self.bn = nn.BatchNorm1d(out_lin) if self.batch_normalize else None

    def forward(self, x):
        x = self.lin1(x)
        if self.batch_normalize and (x.size(0) != 1 or not self.training):
            x = self.bn(x)
        return F.leaky_relu(x)


class EdgeLinear(nn.Module):
    def __init__(self, setting_param, in_lin, out_lin):
        super().__init__()
        self.lin1 = Linear(in_lin, out_lin)
        self.batch_normalize = setting_param["batch_normalize"]
        self.bn = nn.BatchNorm1d(out_lin) if self.batch_normalize else None

    def forward(self, x):
        if x.shape[0] == 0:
            return None
        x = self.lin1(x)
        if self.batch_normalize and (x.size(0) != 1 or not self.training):
            x = self.bn(x)
        return F.leaky_relu(x)


class ClassificationLayer(nn.Module):
    """MLP prediction head used after the view embeddings are fused."""

    def __init__(self, linear_param):
        super().__init__()
        out_lin = linear_param["out_lin"]
        if out_lin < 4:
            raise ValueError("Model embedding dimension must be at least 4")
        classification = linear_param["classification"]
        self.dropout = linear_param["dropout"]
        self.pre_norm = nn.BatchNorm1d(out_lin)
        self.lin1 = Linear(out_lin, out_lin // 2)
        self.bn1 = nn.BatchNorm1d(out_lin // 2)
        self.lin2 = Linear(out_lin // 2, out_lin // 4)
        self.bn2 = nn.BatchNorm1d(out_lin // 4)
        self.lin3 = Linear(out_lin // 4, classification)

    def forward(self, x):
        if x.size(0) != 1 or not self.training:
            x = self.pre_norm(x)
        x = self.lin1(x)
        if x.size(0) != 1 or not self.training:
            x = self.bn1(x)
        x = F.leaky_relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        if x.size(0) != 1 or not self.training:
            x = self.bn2(x)
        x = F.leaky_relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin3(x)


def _build_readout_layer(in_dim, out_dim, setting_param):
    if not setting_param["use_kan_readout"]:
        return Linear(in_dim, out_dim), None

    layer = KANLinear(
        in_dim,
        out_dim,
        grid_size=setting_param["kan_grid_size"],
        add_bias=True,
        use_residual=setting_param["kan_readout_residual"],
        adaptive_freq=setting_param["kan_adaptive_freq"],
        freq_scale=setting_param["kan_freq_scale"],
        input_norm=setting_param["kan_input_norm"],
    )
    norm_type = setting_param["kan_readout_norm"]
    if norm_type == "batchnorm":
        norm = nn.BatchNorm1d(out_dim)
    elif norm_type == "layernorm":
        norm = nn.LayerNorm(out_dim)
    else:
        norm = None
    return layer, norm


def _apply_readout_norm(norm, x, training):
    if norm is None:
        return x
    if isinstance(norm, nn.BatchNorm1d) and x.size(0) == 1 and training:
        return x
    return norm(x)


class GNN_Graph(nn.Module):
    def __init__(
        self,
        setting_param,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        in_lin,
        out_lin,
        num_layers_self,
        edge_dim,
        heads,
    ):
        super().__init__()
        self.device = setting_param["device"]
        self.model = setting_param["model"]
        self.dropout = setting_param["dropout"]
        self.batch_normalize = setting_param["batch_normalize"]
        self.num_layers = num_layers
        self.num_layers_self = num_layers_self
        self.convs, self.bns, self.atom_grus = GNN_Conv(
            setting_param,
            in_channels,
            hidden_channels,
            out_channels,
            num_layers,
            edge_dim,
            heads,
        )
        self.mol_conv = GATv2Conv(
            out_channels, in_lin, add_self_loops=False
        ).to(self.device)
        self.mol_bns = nn.BatchNorm1d(in_lin).to(self.device) if self.batch_normalize else None
        self.mol_gru = GRUCell(in_lin, out_channels).to(self.device)
        self.lin, self.readout_norm = _build_readout_layer(
            in_lin, out_lin, setting_param
        )
        self.final_conv_acts = None

    def forward(self, data, batch):
        x = data.x_g.float()
        edge_index = data.edge_index_g.long()
        edge_attr = (
            data.edge_attr_g.float()
            if hasattr(data, "edge_attr_g") and data.edge_attr_g is not None
            else None
        )
        att_mol_stack = []

        for layer in range(self.num_layers):
            h = self.convs[layer](x, edge_index, edge_attr=edge_attr)
            if self.batch_normalize and (h.size(0) != 1 or not self.training):
                h = self.bns[layer](h)
            h = F.elu_(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = self.atom_grus[layer](h, x)
            x = F.leaky_relu(x)
        self.final_conv_acts = x

        row = torch.arange(batch.size(0), device=batch.device)
        mol_edge_index = torch.stack([row, batch], dim=0)
        out = F.leaky_relu(global_add_pool(x, batch))

        for _ in range(self.num_layers_self):
            h, attention = self.mol_conv(
                (x, out), mol_edge_index, return_attention_weights=True
            )
            if self.batch_normalize and (h.size(0) != 1 or not self.training):
                h = self.mol_bns(h)
            h = F.elu_(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            out = self.mol_gru(h, out)
            out = F.leaky_relu(out)
            att_mol_stack.append(attention[1])

        out = F.dropout(out, p=self.dropout, training=self.training)
        out = self.lin(out)
        out = _apply_readout_norm(self.readout_norm, out, self.training)
        att_mol_mean = (
            torch.mean(torch.stack(att_mol_stack), dim=0)
            if att_mol_stack else None
        )
        return out, (attention[0] if att_mol_stack else None, att_mol_mean)


class GNN_Reduced(nn.Module):
    def __init__(
        self,
        setting_param,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        in_lin,
        out_lin,
        num_layers_self,
        edge_dim,
        heads,
    ):
        super().__init__()
        self.device = setting_param["device"]
        self.model = setting_param["model"]
        self.dropout = setting_param["dropout"]
        self.batch_normalize = setting_param["batch_normalize"]
        self.num_layers = num_layers
        self.num_layers_self = num_layers_self
        self.convs, self.bns, self.atom_grus = GNN_Conv(
            setting_param,
            in_channels,
            hidden_channels,
            out_channels,
            num_layers,
            edge_dim,
            heads,
        )
        self.mol_conv = GATv2Conv(
            out_channels, in_lin, add_self_loops=False
        ).to(self.device)
        self.mol_bns = nn.BatchNorm1d(in_lin).to(self.device) if self.batch_normalize else None
        self.mol_gru = GRUCell(in_lin, out_channels).to(self.device)
        self.lin, self.readout_norm = _build_readout_layer(
            in_lin, out_lin, setting_param
        )

    def forward(self, data, batch):
        x = data.x_r.float()
        edge_index = data.edge_index_r.long()
        edge_attr = (
            data.edge_attr_r.float()
            if hasattr(data, "edge_attr_r") and data.edge_attr_r is not None
            else None
        )
        att_mol_stack = []

        for layer in range(self.num_layers):
            h = self.convs[layer](x, edge_index, edge_attr=edge_attr)
            if self.batch_normalize and (h.size(0) != 1 or not self.training):
                h = self.bns[layer](h)
            h = F.elu_(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = self.atom_grus[layer](h, x)
            x = F.leaky_relu(x)

        row = torch.arange(batch.size(0), device=batch.device)
        mol_edge_index = torch.stack([row, batch], dim=0)
        out = F.leaky_relu(global_add_pool(x, batch))

        for _ in range(self.num_layers_self):
            h, attention = self.mol_conv(
                (x, out), mol_edge_index, return_attention_weights=True
            )
            if self.batch_normalize and (h.size(0) != 1 or not self.training):
                h = self.mol_bns(h)
            h = F.elu_(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            out = self.mol_gru(h, out)
            out = F.leaky_relu(out)
            att_mol_stack.append(attention[1])

        out = F.dropout(out, p=self.dropout, training=self.training)
        out = self.lin(out)
        out = _apply_readout_norm(self.readout_norm, out, self.training)
        att_mol_mean = (
            torch.mean(torch.stack(att_mol_stack), dim=0)
            if att_mol_stack else None
        )
        return out, (attention[0] if att_mol_stack else None, att_mol_mean)


def GNN_Conv(
    setting_param, in_channels, hidden_channels, out_channels, num_layers, edge_dim, heads
):
    if num_layers < 2:
        raise ValueError("num_layers must be at least 2")
    device = setting_param["device"]
    model = setting_param["model"]
    batch_normalize = setting_param["batch_normalize"]
    dropout = setting_param["dropout"]
    convs = nn.ModuleList()
    bns = nn.ModuleList() if batch_normalize else None
    atom_grus = nn.ModuleList()

    if model == "GAT":
        convs.append(
            GATv2Conv(
                in_channels, hidden_channels, heads=heads,
                edge_dim=edge_dim, add_self_loops=True,
            ).to(device)
        )
        if batch_normalize:
            bns.append(nn.BatchNorm1d(heads * hidden_channels).to(device))
        atom_grus.append(GRUCell(heads * in_channels, hidden_channels).to(device))
        for _ in range(num_layers - 2):
            convs.append(
                GATv2Conv(
                    hidden_channels, hidden_channels, heads=heads,
                    edge_dim=edge_dim, add_self_loops=True,
                ).to(device)
            )
            if batch_normalize:
                bns.append(nn.BatchNorm1d(heads * hidden_channels).to(device))
            atom_grus.append(
                GRUCell(heads * hidden_channels, hidden_channels).to(device)
            )
        convs.append(
            GATv2Conv(
                hidden_channels, out_channels, heads=heads, concat=False,
                edge_dim=edge_dim, add_self_loops=True,
            ).to(device)
        )
        if batch_normalize:
            bns.append(nn.BatchNorm1d(out_channels).to(device))
        atom_grus.append(GRUCell(hidden_channels, out_channels).to(device))
    elif model == "GIN":
        convs.append(
            GINEConv(
                nn.Sequential(GIN_Sequential(in_channels, hidden_channels, dropout)),
                edge_dim=edge_dim,
            ).to(device)
        )
        if batch_normalize:
            bns.append(nn.BatchNorm1d(hidden_channels).to(device))
        atom_grus.append(GRUCell(in_channels, hidden_channels).to(device))
        for _ in range(num_layers - 2):
            convs.append(
                GINEConv(
                    nn.Sequential(
                        GIN_Sequential(hidden_channels, hidden_channels, dropout)
                    ),
                    edge_dim=edge_dim,
                ).to(device)
            )
            if batch_normalize:
                bns.append(nn.BatchNorm1d(hidden_channels).to(device))
            atom_grus.append(
                GRUCell(hidden_channels, hidden_channels).to(device)
            )
        convs.append(
            GINEConv(
                nn.Sequential(GIN_Sequential(hidden_channels, out_channels, dropout)),
                edge_dim=edge_dim,
            ).to(device)
        )
        if batch_normalize:
            bns.append(nn.BatchNorm1d(out_channels).to(device))
        atom_grus.append(GRUCell(hidden_channels, out_channels).to(device))
    else:
        raise ValueError(f"Unsupported model: {model}")
    return convs, bns, atom_grus


class GIN_Sequential(nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout):
        super().__init__()
        self.lin1 = Linear(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.leakyrelu1 = nn.LeakyReLU()
        self.lin2 = Linear(hidden_channels, hidden_channels)
        self.dropout = dropout

    def forward(self, x):
        x = self.lin1(x)
        if x.size(0) != 1 or not self.training:
            x = self.bn1(x)
        x = self.leakyrelu1(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x)
