import numpy as np
import torch
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


class SegmentationMetrics3D:
    def __init__(self, pred_list, gt_list):
        """
        初始化类，传入预测结果和真实标签的列表
        pred_list: 预测3D数组的列表 (list of numpy arrays)
        gt_list: 真实标签3D数组的列表 (list of numpy arrays)
        """
        assert len(pred_list) == len(gt_list), "预测列表和真实标签列表长度必须相同"
        self.pred_list = pred_list
        self.gt_list = gt_list

    def _compute_metrics_for_pair(self, pred_3d, gt_3d):
        """
        计算单个3D数组对的所有指标
        """
        assert pred_3d.shape == gt_3d.shape, "预测结果和真实标签的维度必须一致"
        
        tp = np.sum((pred_3d == 1) & (gt_3d == 1))  # 真阳性
        fp = np.sum((pred_3d == 1) & (gt_3d != 1))  # 假阳性
        tn = np.sum((pred_3d != 1) & (gt_3d != 1))  # 真阴性
        fn = np.sum((pred_3d != 1) & (gt_3d == 1))  # 假阴性

        # 计算指标
        smooth = 1e-6  # 避免除零错误
        dice = 2 * tp / (2 * tp + fp + fn + smooth)     
        area_intersect, area_union, area_pred_label, area_label = self.intersect_and_union(pred_3d, gt_3d)
        dice_2 = 2 * area_intersect/(area_pred_label+area_label)
        jaccard = tp / (tp + fp + fn + smooth)
        accuracy = (tp + tn) / (tp + fp + tn + fn + smooth)
        sensitivity = tp / (tp + fn + smooth)
        specificity = tn / (tn + fp + smooth)
        precision = tp / (tp + fp + smooth)
        # print('Dice:',dice)
        # print('Dice2:',dice_2)
        return {
            "Dice": dice,
            "Dice_2": dice_2,
            "IoU": jaccard,
            "Accuracy": accuracy,
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "Precision": precision
        }

    def get_average_metrics(self):
        """
        计算所有数组对的平均指标
        """
        total_metrics = {
            "Dice": 0.0,
            "Dice_2":0.0,
            "IoU": 0.0,
            "Accuracy": 0.0,
            "Sensitivity": 0.0,
            "Specificity": 0.0,
            "Precision": 0.0
        }

        # 遍历每对 pred 和 gt 数组
        for pred_3d, gt_3d in zip(self.pred_list, self.gt_list):
            metrics = self._compute_metrics_for_pair(pred_3d, gt_3d)
            for key in total_metrics:
                total_metrics[key] += metrics[key]

        # 计算平均值
        num_samples = len(self.pred_list)
        average_metrics = {key: total_metrics[key] / num_samples for key in total_metrics}
        
        return average_metrics
    
    @staticmethod #定义静态方法，静态方法不接收self参数
    def intersect_and_union(pred_label: torch.tensor, label: torch.tensor):
        # Calculate Intersection and Union.
        num_classes = 3
        ignore_index = 255
        mask = label != ignore_index
        pred_label = torch.from_numpy(pred_label[mask])
        label = torch.from_numpy(label[mask].astype(np.uint8))
        intersect = pred_label[pred_label == label].clone().detach()
        # intersect = torch.tensor(pred_label[pred_label == label])
        area_intersect = torch.histc(
            intersect.float(), bins=(num_classes), min=0,
            max=num_classes - 1).cpu() 
        area_pred_label = torch.histc(
            pred_label.float(), bins=(num_classes), min=0,
            max=num_classes - 1).cpu()
        area_label = torch.histc(
            label.float(), bins=(num_classes), min=0,
            max=num_classes - 1).cpu()
        area_union = area_pred_label + area_label - area_intersect
        return area_intersect, area_union, area_pred_label, area_label
    


class ClassificationMetrics3D:
    def __init__(self, gt_list, pred_list):
        """
        初始化 ClassificationMetrics3D 类.
        
        参数:
            gt_list (list): 真实标签列表，仅包含0和1.
            pred_list (list): 预测标签列表，仅包含0和1.
        """
        if len(gt_list) != len(pred_list):
            raise ValueError("gt_list 和 pred_list 的长度必须相同")
        
        self.gt_list = gt_list
        self.pred_list = pred_list
        self.confusion = confusion_matrix(gt_list, pred_list)

    def accuracy(self):
        """计算准确率"""
        return accuracy_score(self.gt_list, self.pred_list)

    def precision(self):
        """计算精确率"""
        return precision_score(self.gt_list, self.pred_list)

    def recall(self):
        """计算召回率"""
        return recall_score(self.gt_list, self.pred_list)

    def f1_score(self):
        """计算 F1 分数"""
        return f1_score(self.gt_list, self.pred_list)

    def specificity(self):
        """计算特异度"""
        tn, fp, fn, tp = self.confusion.ravel()
        return tn / (tn + fp)
    
    def auc(self):
        """计算 AUC 分数"""
        return roc_auc_score(self.gt_list, self.pred_list)

    def get_metrics(self):
        """返回所有指标的字典"""
        return {
            "Accuracy": self.accuracy(),
            "Precision": self.precision(),
            "Sensitivity": self.recall(),
            "F1 Score": self.f1_score(),
            "Specificity": self.specificity(),
            'AUC': self.auc(),
            'confusion': self.confusion
        }

