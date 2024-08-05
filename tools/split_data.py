import os

root_path = '/image_upload/20240527-01/'
img = os.path.join(root_path,'image')
msk = os.path.join(root_path,'mask')

dst_img = '/media/majiechao/EMVI_cls/nii/'
dst_ori = '/media/majiechao/EMVI_cls/ori_data/'
dst_mask = '/media/majiechao/EMVI_cls/mask/'

def split_nii():
    for i in os.listdir(img):
        new_name = i.split(']')[0].split('[')[1].zfill(6)
        old_path = os.path.join(img,i)
        # dst_path = os.path.join(dst_img)
        cmd1 = 'ln -s '+old_path.replace(' ','\ ')+' '+dst_img
        # os.system(cmd1)
        cmd2 = 'mv '+ os.path.join(dst_img,i).replace(' ','\ ') +' ' +os.path.join(dst_img,new_name+'.nii.gz')
        # os.system(cmd2)


def split_mask():
    for i in os.listdir(msk):
        if 'ori' in i:
            new_name = i.split('_')[0].zfill(6)
            old_path = os.path.join(msk,i)
            cmd = 'ln -s '+old_path.replace(' ','\ ')+' '+os.path.join(dst_ori,new_name+'.nii.gz')
            os.system(cmd)
        if 'pred' in i:
            new_name = i.split('_')[0].zfill(6)
            old_path = os.path.join(msk,i)
            cmd = 'ln -s '+old_path.replace(' ','\ ')+' '+os.path.join(dst_mask,new_name+'.nii.gz')
            os.system(cmd)
split_mask()
    