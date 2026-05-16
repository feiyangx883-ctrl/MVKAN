######################
### Import Library ###
######################

# My library
from molgraph.dataset import *
from molgraph.graphmodel import *
from molgraph.training import *
from molgraph.testing import *
from molgraph.visualize1 import *
from molgraph.experiment import *
from molgraph.visualize_attention import *
from molgraph.testingconsensus import getPrediction, getPredictionConsensus, getPredictionFold
from molgraph.interpret import display_interpret_weight, getReducedGraph
# General library
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
# pytorch
import torch
import pytorch_lightning as pl
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
torch.set_default_dtype(torch.float64)
# Ensure that all operations are deterministic on GPU (if used) for reproducibility
torch.backends.cudnn.deterministic = True

####################
### Main Program ###
####################

if __name__ == '__main__':
    print(os.environ["CUBLAS_WORKSPACE_CONFIG"])
    parser = ArgumentParser()
    args = parser.getArgument()
    print(args)

    file = args.file
    smiles = args.smiles 
    task = args.task
    splitting = args.splitting 
    splitting_fold = args.fold
    splitting_seed = args.splitting_seed

    # get validated dataset
    datasets = getDataset(file, smiles, task, splitting)
    # compute positive weight for classification
    if args.graphtask == 'classification':
        args.pos_weight = getPosWeight(datasets)
        print('pos_weight:', args.pos_weight)
    # generate dataset splitting
    datasets_splitted = generateDatasetSplitting(file, splitting, splitting_fold, splitting_seed)
    # generate all graph dataset
    datasets_graph = generateGraphDataset(file)
    # generate all reduced graph dataset
    dict_reducedgraph = dict()
    for g in args.reduced:
        if g == 'substructure':
            for i in range(splitting_fold):
                vocab_file = file+'_'+str(i)
                if not os.path.exists('vocab/'+vocab_file+'.txt'):
                    generateVocabTrain(file, splitting_seed, splitting_fold, vocab_len=args.vocab_len)
                dict_reducedgraph[g] = generateReducedGraphDict(file, g, vocab_file=vocab_file)
        else:
            dict_reducedgraph[g] = generateReducedGraphDict(file, g)
        
    trainer = Trainer(args)
    trainer.train()

    args_test = dict()
    # Load model
    # ts = "2022-Aug-24-16:16:35"
    # args_test['log_folder_name'] = os.path.join(*[args.file, args.model+'_'+args.reduced+'_'+args.schema, f"{ts}"])
    args_test['log_folder_name'] = trainer.log_folder_name
    args_test['exp_name'] = args.experiment_number
    args_test['fold_number'] = 0
    args_test['seed'] = args.seed

    test_loader, datasets_test =  generateDataLoaderTesting(args.file, args.batch_size)

    tester = Tester(args, args_test)
    tester.test(test_loader, return_attention_weights=True)

    x_embed = tester.getXEmbed()
    y_test = tester.getYTest()
    path = 'dataset/'+trainer.log_folder_name+'/results'
    legend = getLegend(args.graphtask, y_test)

    # 2. 获取注意力权重
    att_mol = tester.getAttentionMol()

    # 3. 可视化
    smiles = "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
    atom_weights = att_mol['atom'][1].cpu().numpy()  # 提取原子注意力
    fig = visualize_molecule_attention(smiles, atom_weights)
    fig.savefig(path + "/attention_visualization.png", dpi=300)
    plt.close(fig)
    
    # Ensure legend is a list of pure Python strings to avoid matplotlib FutureWarning
    if isinstance(legend, np.ndarray):
        legend = legend.tolist()
    if legend is not None:
        legend = [str(x) for x in legend]

    # visualize_pca(x_embed, y_test, title=args.file, path=path, legend=legend)
    # visualize_tsne(x_embed, y_test, title=args.file, path=path, legend=legend)
    # 运行多折共识预测并生成可视化
    # run_consensus_visualization(args, args_test, datasets_graph, datasets_splitted, path)

    print('COMPLETED!')
