import torch 
from collections import OrderedDict

new_state_dict = OrderedDict()
state_dict = torch.load('/home/mjc/code/medseg_dev/pretrain/iter_20000.pth')
for i, d in state_dict.items():
    if i=='state_dict':
        for k, v in d.items():
            k = k.replace('backbone.', '')
            k = k.replace('neck.', '')
            new_state_dict[k] = v
        state_dict[i]=new_state_dict
            
torch.save(new_state_dict, 'modified_iter_20000.pth')       
    #     k = k.replace('backbone.', '')   # remove prefix backbone.
    #     # k = k.replace('attn.qkv.weight', 'attn.attn.in_proj_weight')
    #     # k = k.replace('attn.qkv.bias', 'attn.attn.in_proj_bias')
    #     # k = k.replace('attn.proj.weight', 'attn.attn.out_proj.weight')
    #     # k = k.replace('attn.proj.bias', 'attn.attn.out_proj.bias')
    #     new_state_dict[k] = v

# torch.save(new_state_dict, 'modified_iter_20000.pth')