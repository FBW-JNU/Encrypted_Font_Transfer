
# %%
import os
import time
from data.dataset import TextDataset, TextDatasetval, BinSecretDataset
import torch
import cv2
import os
import numpy as np
from models.model import *
from params import *
from torch import nn
from data.dataset import get_transform
import pickle
from PIL import Image
import tqdm
import shutil
from torchvision import transforms

# %%
text = "I don't know if we each have a destiny or if we're all just floating around accident alike on a breeze."
output_path = 'results'
CORRECT_KEY_FRACTION = 1.0
KEY_MASK_SEED = 0


def controlled_key(key, fraction, seed):
    if key.numel() != 512 or not ((key == 0) | (key == 1)).all():
        raise ValueError('Expected a binary 512-bit key')
    matches = 512 * fraction
    if not 0 <= fraction <= 1 or matches != int(matches):
        raise ValueError('The fraction must correspond to an exact number of matching bits out of 512')
    positions = torch.randperm(512, generator=torch.Generator().manual_seed(seed))
    changed = key.reshape(-1).clone()
    flipped = positions[int(matches):].to(key.device)
    changed[flipped] = (changed[flipped] == 0).to(key.dtype)
    changed = changed.reshape_as(key)
    assert (changed == key).sum().item() == int(matches)
    return changed

# %%
# model_path = 'files/iam_model.pth'; data_path = 'files/IAM-32.pickle' #(iam)
# model_path = 'files/cvl_model.pth'; data_path = 'files/CVL-32.pickle' #(cvl)
# model_path = 'files/iam_model.pth'; data_path = 'files/CVL-32.pickle' #(iam-cvl-cross)
# model_path = 'files/cvl_model.pth'; data_path = 'files/IAM-32.pickle' #(cvl-iam-cross)#

exp_name = 'IAM-JPEGCompTest-240731'
model_path = 'saved_models/' + exp_name + '/model.pth';
data_path = 'files/CVL-32.pickle'  # (cvl)
key_path = 'saved_models/' + exp_name + '/key.pt'

UNI_KEY = torch.load(key_path)
generation_key = controlled_key(UNI_KEY, CORRECT_KEY_FRACTION, KEY_MASK_SEED)
# %%
print('(1) Loading dataset files...')

TextDatasetObjval = TextDatasetval(base_path=data_path, num_examples=15)
datasetval = torch.utils.data.DataLoader(
    TextDatasetObjval,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
    pin_memory=True, drop_last=True,
    collate_fn=TextDatasetObjval.collate_fn)

print('(2) Loading model...')

model = TRGAN()
model.load_state_dict(torch.load(model_path))
model.eval()
print(model_path + ' : Model loaded Successfully')

print('(3) Loading text content...')
text_encode = [j.encode() for j in text.split(' ')]
eval_text_encode, eval_len_text = model.netconverter.encode(text_encode)
eval_text_encode = eval_text_encode.to('cuda:0').repeat(batch_size, 1, 1)

# %%
# 密钥有效性实验

if os.path.isdir(output_path): shutil.rmtree(output_path)
os.makedirs(output_path, exist_ok=True)

for i, data_val in enumerate(tqdm.tqdm(datasetval)):
    model._set_input(data_val, generation_key.to(DEVICE))

    page_val = model._generate_page(data_val['simg'].to(DEVICE), data_val['swids'], eval_text_encode, eval_len_text)

    cv2.imwrite(output_path + '/image' + str(i) + '.png', page_val * 255)  # 保存实验图像

print('\nOutput images saved in : ' + output_path)

# %%
# 计算提取水印的误码率
# if os.path.isdir(output_path): shutil.rmtree(output_path)
os.makedirs(output_path, exist_ok=True)
from models.noise_layer import Noiser
from noiser import Noiser_ze
keyHashNet = model.keyHashNet
hash_path = os.path.join('saved_models', exp_name, 'hashNet.pth')
keyHashNet.load_state_dict(torch.load(hash_path))
#noiser = Noiser_ze()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
noiser = Noiser_ze(device=device)
KEY = (UNI_KEY * 6 - 3).repeat(batch_size, 1)
mse_sum = 0.0
bit_errors = 0
total_bits = 0
last_target_key = None
last_extracted_key = None

with torch.no_grad():
    for i, data_val in enumerate(tqdm.tqdm(datasetval)):
        # 'simg'是pad之后的字体图像，'swids'是原图像的宽度
        # page_val, sec_img = model._generate_page(data_val['simg'].to(DEVICE), data_val['swids'], sec.to(DEVICE), eval_text_encode, eval_len_text)

        model._set_input(data_val, UNI_KEY)
        model.forward()

        # 当前 Noiser_ze 默认对生成图像添加高斯噪声。
        ext = model.netExt(noiser(model.fake))
        hashKey = torch.round(model.keyHashNet(model.key)).to(DEVICE)
        loss_E = model.l2loss(hashKey, ext)

        # 提取器输出范围为 [0, 1]，以 0.5 为阈值转成比特后计算 BER。
        ext_bits = (ext >= 0.5).to(hashKey.dtype)
        bit_errors += torch.count_nonzero(ext_bits != hashKey).item()
        total_bits += hashKey.numel()
        mse_sum += loss_E.item() * hashKey.numel()

        # 保留测试集最后一个样本的密钥，用于终端对照输出。
        last_target_key = hashKey[-1].detach().cpu().to(torch.int64)
        last_extracted_key = ext_bits[-1].detach().cpu().to(torch.int64)

if total_bits == 0:
    raise RuntimeError("测试数据集为空，无法计算误码率。")

mean_mse = mse_sum / total_bits
ber = bit_errors / total_bits
print(f"loss_E (MSE) = {mean_mse:.8f}")
print(f"BER = {bit_errors}/{total_bits} = {ber:.8f} ({ber * 100:.4f}%)")

def bits_to_string(bits):
    return "".join(str(int(bit)) for bit in bits.flatten().tolist())

print("Original input key (512 bits) =", bits_to_string(UNI_KEY))

target_key_string = bits_to_string(last_target_key)
extracted_key_string = bits_to_string(last_extracted_key)

print("\n128-bit key comparison ('.' = match, 'X' = mismatch):")
for start in range(0, len(target_key_string), 32):
    end = min(start + 32, len(target_key_string))
    target_chunk = target_key_string[start:end]
    extracted_chunk = extracted_key_string[start:end]
    difference_chunk = "".join(
        "." if target_bit == extracted_bit else "X"
        for target_bit, extracted_bit in zip(target_chunk, extracted_chunk)
    )

    print(f"Bits [{start:03d}:{end:03d})")
    print(f"  Target    : {target_chunk}")
    print(f"  Extracted : {extracted_chunk}")
    print(f"  Difference: {difference_chunk}")



# %%
# 保存单个单词的图像

# if os.path.isdir(output_path): shutil.rmtree(output_path)
os.makedirs(output_path, exist_ok=True)
os.makedirs(output_path + '/words/', exist_ok=True)

for i, data_val in enumerate(tqdm.tqdm(datasetval)):

    model._set_input(data_val, generation_key.to(DEVICE))

    words = model._get_words(data_val['simg'].to(DEVICE), data_val['swids'], eval_text_encode, eval_len_text)

    for k, word in enumerate(words):
        word = word.permute(0, 2, 3, 1)
        for b in range(word.shape[0]):
            write_image = word[b].cpu().numpy()
            cv2.imwrite(output_path + '/words/t' + str(i) + '_' + str(k) + '_' + str(b) + '.png', write_image * 255)
print('\nOutput images saved in : ' + output_path)


#计算OCR_LOSS  另外加
# import torch
# import cv2
#
# # 读取随机选择的图片
# random_image = cv2.imread(output_path)
# random_image_tensor = torch.from_numpy(random_image).permute(2, 0, 1).unsqueeze(0).float()
# # 预测OCR结果
# pred_real_OCR = CRNN().to(DEVICE)(random_image_tensor.detach())
#
# # 创建预测文本大小的张量
# preds_size = torch.IntTensor([pred_real_OCR.size(0)] * batch_size).detach()
#
# # 计算OCR损失
# loss_OCR_real = CTCLoss(zero_infinity=True, reduction='none')(pred_real_OCR, text_encode.detach(), preds_size, eval_len_text.detach())
#
# # 计算平均损失
# loss_OCR_real_mean = torch.mean(loss_OCR_real[~torch.isnan(loss_OCR_real)])
#
# print('Calculated OCR Loss:', loss_OCR_real_mean.item())



# %%
# 打印拍摄实验
# --提取密钥
# from data.dataset import FlatFolderDataset
#
# # if os.path.isdir(output_path): shutil.rmtree(output_path)
# os.makedirs(output_path, exist_ok=True)
#
# keyHashNet = model.keyHashNet.to(DEVICE)
# keyHashNet.load_state_dict(torch.load(os.path.join('saved_models', exp_name, 'hashNet.pth')))
#
# wordDataObj = FlatFolderDataset(root="shooting/")
# wordDataLoader = torch.utils.data.DataLoader(
#     wordDataObj,
#     batch_size=batch_size,
#     shuffle=True,
#     num_workers=0,
#     pin_memory=True, drop_last=True)
#
# KEY = (UNI_KEY * 6 - 3).repeat(batch_size, 1)
#
# for i, data_val in enumerate(datasetval):
#
#     word_image = next(iter(wordDataLoader)).to(DEVICE)
#     model._set_input(data_val, UNI_KEY)
#     hashKey = torch.round(model.keyHashNet(model.key.to(DEVICE))).to(DEVICE)
#
#     # 读图 word_image
#     #ext = model.netExt(word_image)
#     #加了噪声层
#     ext = model.netExt(noiser(word_image))
#
#     #print("EXT_KEY: ", torch.round(ext[0].cpu()))
#     loss_E = model.l2loss(hashKey, ext)
#
#     print("loss_E = ", loss_E)

# %%
# 清洗图片数据集用于计算FID
# max_width = 192
# origin_path = '/opt/data/fenghua/IAM/words-integrate/'
# data_output_path = '/opt/data/fenghua/IAM/words-preprocess'
# # if os.path.isdir(data_output_path): shutil.rmtree(data_output_path)
# os.makedirs(data_output_path, exist_ok=True)
#
# images = os.listdir(origin_path)
# for i, imp in enumerate(images):
#     img = Image.open(origin_path + imp).convert('L')
#     h, w = img.size
#
#     img = img.resize((math.floor(h / w * 32), 32))
#     img = np.array(img)
#
#     img = 255 - img
#     img_height, img_width = img.shape[0], img.shape[1]
#     outImg = np.zeros((img_height, max_width), dtype='float32')
#     outImg[:, :img_width] = img[:, :max_width]
#     img = 255 - outImg
#
#     cv2.imwrite(data_output_path + '/words' + str(i) + '.png', img)
#
#     if i > 5000:
#         break

