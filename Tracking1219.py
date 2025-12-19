import os
import numpy as np
from tqdm import tqdm
from scipy.spatial.distance import cdist
import cv2
from skimage import measure

def GlobalThresh(BubbleCount,Firstframe,Currentframe,EP_G,thresh):
    _, dst = cv2.threshold(EP_G, thresh, 255, cv2.THRESH_BINARY)
    labels = measure.label(dst, connectivity = 1)   # 标记连通域
    
    BubbleInfo=np.zeros((1,11))
    Bubblegrid=np.zeros((1,3))

    TempBubbleInfo=np.zeros((1,11))
    TempBubblegrid=np.zeros((1,3))

    properties = measure.regionprops(labels)
    valid_label = set() 
    for prop in properties:
        if prop.area > 5000:   # 只记录大的连通域   大于150个像素点才能保存
            valid_label.add(prop.label)
    current_bw = np.in1d(labels, list(valid_label)).reshape(labels.shape)   # 判断每个像素点label是否在连通域内
    labels1 = measure.label(current_bw, connectivity = 1)
    properties2 = measure.regionprops(labels1)

    for i in range(0,len(properties2)):
        Center = properties2[i].centroid
        if Center[0]*0.6/3839 <= 0.43:
            Area = properties2[i].area
            BubbleCount = BubbleCount+1
            TempBubblegrid = np.ones(int(properties2[i].area))*BubbleCount
            TempBubblegrid = np.column_stack((TempBubblegrid,properties2[i].coords))
            TempBubbleInfo[0,0] = BubbleCount
            TempBubbleInfo[0,1] = Currentframe-Firstframe+1
            TempBubbleInfo[0,2] = Center[1]*0.2/1221
            TempBubbleInfo[0,3] = Center[0]*0.6/3839
            TempBubbleInfo[0,4] == 1
            TempBubbleInfo[0,5] = Area
            TempBubbleInfo[0,6] = max(properties2[i].coords[:,1])
            TempBubbleInfo[0,7] = min(properties2[i].coords[:,1])
            TempBubbleInfo[0,8] = max(properties2[i].coords[:,0])
            TempBubbleInfo[0,9] = min(properties2[i].coords[:,0])
            TempBubbleInfo[0,10]=(TempBubbleInfo[0,8]-TempBubbleInfo[0,9])/(TempBubbleInfo[0,6]-TempBubbleInfo[0,7]+0.00001)
            BubbleInfo=np.vstack((BubbleInfo,TempBubbleInfo))
            Bubblegrid=np.vstack((Bubblegrid,TempBubblegrid))
        else:
            continue
    BubbleInfo = np.delete(BubbleInfo,0,axis=0)
    Bubblegrid = np.delete(Bubblegrid,0,axis=0)

    InfoDir = "Info\\"
    GridDir = "Grid\\"

    if not os.path.exists(InfoDir):
        os.makedirs(InfoDir)
    if not os.path.exists(GridDir):
        os.makedirs(GridDir)

    index = Currentframe-Firstframe+1

    InfoPath = InfoDir+str(index)+".csv"
    GridPath = GridDir+str(index)+".csv"

    np.savetxt(InfoPath, BubbleInfo, fmt='%2f', delimiter=',')
    np.savetxt(GridPath, Bubblegrid, fmt='%2f', delimiter=',')

    return BubbleCount

# ------------------------------ LVT 一帧配对（核心） ------------------------------ #
def lvt_link_once(
    OldBubbleInfo, CurrentBubbleInfo,
    id_col=0, frame_col=1, x_col=2, y_col=3, diam_col=5,
    volume_ratio_range=(0.9, 1.2),
    displacement_factor=0.3,     # 动态位移阈值 = prev_d * 0.3
    up_is_negative_y=False,
    y_backtrack_tol=0.015,        # 允许少量向下/反向回退
    pixel_to_physical=1,
    excluded_prev=None,           # 新增：需排除的上一帧索引集合
    excluded_cur=None             # 新增：需排除的当前帧索引集合
):
    """
    返回:
      matched_pairs: list[(k_old, j_cur)]   —— 旧帧索引 -> 当前帧索引 的一对一匹配（同一轨迹）
      pairs_matrix : ndarray  每一行: [old_id, cur_id, dist, vol_ratio, dy, valid(=1)]
      used_prev, used_cur     : set, 已匹配到的一对索引集合
    """
    if OldBubbleInfo.size == 0 or CurrentBubbleInfo.size == 0:
        return [], np.zeros((0,6)), set(), set()
    
    if excluded_prev is None: excluded_prev = set()
    if excluded_cur is None: excluded_cur = set()

    prev_xy  = OldBubbleInfo[:, [x_col, y_col]]
    cur_xy   = CurrentBubbleInfo[:, [x_col, y_col]]
    prev_d   = 2*np.sqrt(OldBubbleInfo[:, diam_col]*pixel_to_physical/np.pi)
    cur_d    = 2*np.sqrt(CurrentBubbleInfo[:, diam_col]*pixel_to_physical/np.pi)
    prev_ids = OldBubbleInfo[:, id_col].astype(int)
    cur_ids  = CurrentBubbleInfo[:, id_col].astype(int)
    # 距离矩阵
    dist = cdist(cur_xy, prev_xy)                     # (Nc x Np)
    # 直径比
    diam_ratio = cur_d[:, None] / prev_d[None, :]
    vol_ratio  = diam_ratio
    ok_ratio   = (vol_ratio >= volume_ratio_range[0]) & (vol_ratio <= volume_ratio_range[1])

    # 动态位移阈值（上一帧直径做参考）
    ok_dist = dist <= (displacement_factor * prev_d[None, :])

    # 单向上移 + 容差
    dy = cur_xy[:, 1][:, None] - prev_xy[:, 1][None, :]
    if up_is_negative_y:
        ok_up = (cur_xy[:, 1][:, None] <= prev_xy[:, 1][None, :] + y_backtrack_tol)
    else:
        ok_up = (cur_xy[:, 1][:, None] >= prev_xy[:, 1][None, :] - y_backtrack_tol)

    feasible = ok_dist & ok_ratio & ok_up

    # 简单贪心：对每个当前，选一个最近且未占用的上一帧
    used_prev = set()
    matched_pairs = []
    for r in range(dist.shape[0]):
        # 如果当前气泡已经在之前的步骤（如聚并）中使用过，则跳过
        if r in excluded_cur:
            continue
            
        cand_cols = np.where(feasible[r])[0]
        if cand_cols.size == 0:
            continue
        order = np.argsort(dist[r, cand_cols])
        chosen = None
        for u in order:
            c = cand_cols[u]
            # 确保候选的前一帧气泡未被 LVT 使用，也未在之前的步骤（如破碎）中使用
            if c not in used_prev and c not in excluded_prev:
                chosen = c
                break
        if chosen is not None:
            used_prev.add(chosen)
            matched_pairs.append((int(chosen), int(r)))  # (k_old, j_cur)

    # pairs_matrix（用于保存/调试）
    pairs_list = []
    used_cur = set()
    for k_old, j_cur in matched_pairs:
        pairs_list.append([
            int(prev_ids[k_old]),
            int(cur_ids[j_cur]),
            float(dist[j_cur, k_old]),
            float(vol_ratio[j_cur, k_old]),
            float(dy[j_cur, k_old]),
            1.0
        ])
        used_cur.add(j_cur)

    pairs_matrix = np.array(pairs_list, dtype=float)
    return matched_pairs, pairs_matrix, used_prev, used_cur

# ------------------------------ 主流程 ------------------------------ #
def BubblefateTrace_LVT(
    framecount,
    start_frame=1,
    info_dir="Info",
    grid_dir="Grid",
    # --- 关系矩阵 ---
    save_relation_matrix=True,
    relation_matrix_dir="RelationMatrices",
    # --- LVT 参数 ---
    volume_ratio_range=(0.9, 1.2),
    displacement_factor=0.1,
    up_is_negative_y=False,
    y_backtrack_tol=0.005,
    pixel_to_physical=1
):
    """
    改进版的气泡命运追踪函数。
    修改顺序：先聚并，后破碎，最后LVT跟踪。
    """
    Thresh = 0 # 重叠度阈值

    # 1. 初始化轨迹
    init_path = os.path.join(info_dir, f"{start_frame}.csv")
    if not os.path.exists(init_path):
        print(f"错误：起始帧文件 {init_path} 不存在！")
        return None, None, None
    InitBubbleInfo = np.loadtxt(init_path, delimiter=",").reshape(-1, 11)
    init_ids = InitBubbleInfo[:, 0]
    Bubbletrace = np.zeros((int(framecount), len(init_ids)))
    Bubbletrace[0, :] = init_ids

    Bubblecoalescence = np.zeros((1, 3))
    Bubblesplit = np.zeros((1, 3))
    
    # 确保关系矩阵保存目录存在
    if save_relation_matrix and not os.path.exists(relation_matrix_dir):
        os.makedirs(relation_matrix_dir)

    # 2. 遍历帧进行追踪
    for i in tqdm(range(start_frame + 1, start_frame+framecount), desc="Bubble Tracking"):
        # --- 数据读取 ---
        cur_info_path = os.path.join(info_dir, f"{i}.csv")
        old_info_path = os.path.join(info_dir, f"{i-1}.csv")
        if not (os.path.exists(cur_info_path) and os.path.exists(old_info_path)):
            continue

        CurrentBubbleInfo = np.loadtxt(cur_info_path, delimiter=",").reshape(-1, 11)
        OldBubbleInfo = np.loadtxt(old_info_path, delimiter=",").reshape(-1, 11)
        if CurrentBubbleInfo.size == 0 or OldBubbleInfo.size == 0:
            continue
            
        cur_ids = CurrentBubbleInfo[:, 0].astype(int)
        old_ids = OldBubbleInfo[:, 0].astype(int)
        Nc, Np = len(cur_ids), len(old_ids) # 当前帧气泡数, 上一帧气泡数

        # --- A. 计算所有关系度量 ---
        # (A.1) LVT相关度量：距离、体积比、Y位移
        prev_xy = OldBubbleInfo[:, [2, 3]]
        cur_xy = CurrentBubbleInfo[:, [2, 3]]
        dist_matrix = cdist(cur_xy, prev_xy)

        prev_d = 2 * np.sqrt(OldBubbleInfo[:, 5] * pixel_to_physical / np.pi)
        cur_d = 2 * np.sqrt(CurrentBubbleInfo[:, 5] * pixel_to_physical / np.pi)
        vol_ratio_matrix = (cur_d[:, None] / prev_d[None, :]) ** 2

        dy_matrix = cur_xy[:, 1][:, None] - prev_xy[:, 1][None, :]

        # (A.2) 重叠度矩阵
        IoU_matrix = np.zeros((Nc, Np))
        cur_grid_path = os.path.join(grid_dir, f"{i}.csv")
        old_grid_path = os.path.join(grid_dir, f"{i-1}.csv")
        if os.path.exists(cur_grid_path) and os.path.exists(old_grid_path):
            NewGrid = np.loadtxt(cur_grid_path, delimiter=",")
            OldGrid = np.loadtxt(old_grid_path, delimiter=",")
            # 使用字典进行快速像素查找
            old_grid_map = {oid: set(map(tuple, OldGrid[OldGrid[:, 0] == oid, 1:3])) for oid in old_ids}
            new_grid_map = {cid: set(map(tuple, NewGrid[NewGrid[:, 0] == cid, 1:3])) for cid in cur_ids}

            for r, cid in enumerate(cur_ids):
                for c, oid in enumerate(old_ids):
                    set_new = new_grid_map.get(cid, set())
                    set_old = old_grid_map.get(oid, set())
                    if not set_new or not set_old: continue
                    
                    common_count = len(set_new.intersection(set_old))
                    union_count = len(set_new) + len(set_old) - common_count
                    IoU_matrix[r, c] = common_count / union_count

        # (A.3) 保存关系矩阵
        if save_relation_matrix:
            relation_data = np.stack([
                dist_matrix,
                vol_ratio_matrix,
                dy_matrix,
                IoU_matrix,
            ], axis=-1)
            
            matrix_path = os.path.join(relation_matrix_dir, f"Relations_{i-1}_to_{i}.npz")
            np.savez_compressed(
                matrix_path,
                relation_data=relation_data,
                prev_ids=old_ids,
                curr_ids=cur_ids
            )

        # --- B. 基于关系矩阵进行命运判断 (顺序：聚并 -> 破碎 -> LVT) ---
        used_prev_indices = set()
        used_cur_indices = set()
        prev_row_idx = i - 1 - start_frame
        cur_row_idx = i - start_frame

        # (B.1) 优先处理聚并 (Coalescence, 2 Old -> 1 New)
        for j in range(Nc):
            TF = IoU_matrix[j, :] > Thresh
            cand_indices = np.where(TF)[0]
            
            # 只有当正好与2个旧气泡有重叠时才判定为聚并
            if np.sum(TF) == 2:
                cand_old_ids = old_ids[cand_indices]
                TF1 = OldBubbleInfo[:, 0] == cand_old_ids[0]
                TF2 = OldBubbleInfo[:, 0] == cand_old_ids[1]
                Area1 = OldBubbleInfo[TF1, 5]
                Area2 = OldBubbleInfo[TF2, 5]
                DaughterArea = Area1 + Area2 # 此处DaughterArea实为MergedArea的理论值
                MotherArea = CurrentBubbleInfo[j, 5] # 此处MotherArea实为Current Merged Bubble Area

                if 0.6 <= (MotherArea / DaughterArea) <= 1.4:
                    temprecord = np.vstack((cur_ids[j], cand_old_ids[0], cand_old_ids[1]))
                    Bubblecoalescence = np.vstack((Bubblecoalescence, temprecord.T))

                    # 为合并后的气泡创建追踪列
                    tempcol = np.zeros((int(framecount), 1))
                    tempcol[cur_row_idx, 0] = cur_ids[j]
                    Bubbletrace = np.column_stack((Bubbletrace, tempcol))
                    
                    # 标记已处理
                    used_cur_indices.add(j)
                    used_prev_indices.update(cand_indices)

        # (B.2) 处理破碎 (Split, 1 Old -> 2 New)
        for k in range(Np):
            if k in used_prev_indices: continue # 如果已参与聚并则跳过
            
            TF = IoU_matrix[:, k] > Thresh
            cand_indices = np.where(TF)[0]
            
            if len(cand_indices) == 2:
                # 检查候选子气泡是否已被使用 (比如被其他聚并事件占用)
                if cand_indices[0] in used_cur_indices or cand_indices[1] in used_cur_indices:
                    continue

                MotherArea = OldBubbleInfo[k, 5]
                cand_cur_ids = cur_ids[cand_indices]
                Area1 = CurrentBubbleInfo[CurrentBubbleInfo[:, 0] == cand_cur_ids[0], 5]
                Area2 = CurrentBubbleInfo[CurrentBubbleInfo[:, 0] == cand_cur_ids[1], 5]
                DaughterArea = Area1 + Area2
                
                if 0.6 <= (DaughterArea / MotherArea) <= 1.4:
                    # 记录分裂事件
                    temprecord = np.array([[old_ids[k], cand_cur_ids[0], cand_cur_ids[1]]])
                    Bubblesplit = np.vstack((Bubblesplit, temprecord))
                    # 为子气泡创建新的追踪列
                    tempcol = np.zeros((int(framecount), 2))
                    tempcol[cur_row_idx, :] = cand_cur_ids
                    Bubbletrace = np.column_stack((Bubbletrace, tempcol))
                    # 标记已处理
                    used_prev_indices.add(k)
                    used_cur_indices.update(cand_indices)

        # (B.3) 最后进行 LVT “一对一” 匹配 (跳过已处理的 indices)
        matched_pairs, pairs_mat, lvt_used_prev, lvt_used_cur = lvt_link_once(
            OldBubbleInfo, CurrentBubbleInfo,
            volume_ratio_range=volume_ratio_range, displacement_factor=displacement_factor,
            up_is_negative_y=up_is_negative_y, y_backtrack_tol=y_backtrack_tol,
            pixel_to_physical=pixel_to_physical,
            excluded_prev=used_prev_indices, # 传入已处理集合
            excluded_cur=used_cur_indices    # 传入已处理集合
        )
        
        # 更新 LVT 匹配结果到轨迹中
        for k_old, j_cur in matched_pairs:
            old_id = old_ids[k_old]
            cur_id = cur_ids[j_cur]
            cols = np.where(Bubbletrace[prev_row_idx, :] == old_id)[0]
            if cols.size > 0:
                Bubbletrace[cur_row_idx, cols[0]] = cur_id
            else: 
                # 如果轨迹中找不到父气泡（极少见，除非起始帧逻辑有变），新建一列
                tempcol = np.zeros((int(framecount), 1))
                tempcol[prev_row_idx, 0] = old_id
                tempcol[cur_row_idx, 0] = cur_id
                Bubbletrace = np.column_stack((Bubbletrace, tempcol))
        
        # 更新已使用集合，包含 LVT 匹配的
        used_prev_indices.update(lvt_used_prev)
        used_cur_indices.update(lvt_used_cur)

        # (B.4) 处理新生气泡 (既不是聚并，也不是分裂，也没被 LVT 匹配)
        newly_born_indices = set(range(Nc)) - used_cur_indices
        if newly_born_indices:
            new_ids = cur_ids[list(newly_born_indices)]
            tempcol = np.zeros((int(framecount), len(new_ids)))
            tempcol[cur_row_idx, :] = new_ids
            Bubbletrace = np.column_stack((Bubbletrace, tempcol))

    # 3. 清理并返回结果
    if Bubblecoalescence.shape[0] > 1:
        Bubblecoalescence = Bubblecoalescence[1:, :]
    if Bubblesplit.shape[0] > 1:
        Bubblesplit = Bubblesplit[1:, :]

    return Bubbletrace, Bubblecoalescence, Bubblesplit


if __name__ == '__main__':
    width = 1221
    height = 3839
    BedHeight = 0.6
    BedWidth = 0.2
    BubbleCount = 0 #气泡计数，每检测到一个新的气泡则BubbleCount+1，作为当前气泡的ID
    
    # 注意：此处示例循环仅为生成 Info/Grid 文件，如文件已存在可跳过
    for i in tqdm(range(1,3201)):
        firstframe=1
        FileName = "Dst\\"+str(i)+".jpg"
        if os.path.exists(FileName):
            filtered_EPG = cv2.imread(FileName,cv2.IMREAD_GRAYSCALE)
            BubbleCount= GlobalThresh(BubbleCount,firstframe,i,filtered_EPG,204)

    Bubbletrace, Bubblecoalescence, Bubblesplit = BubblefateTrace_LVT(
    3200,
    start_frame=1,                       # 起始帧
    info_dir="Info",
    grid_dir="Grid",
    save_relation_matrix=True,
    relation_matrix_dir="RelationMatrices",
    # --- LVT 参数 ---
    volume_ratio_range=(0.7, 1.3),
    displacement_factor=0.2,
    up_is_negative_y=False,
    y_backtrack_tol=0.002,
    pixel_to_physical = BedHeight*BedWidth/width/height
    )

    np.savetxt("Bubbletrace.csv",Bubbletrace, fmt='%2f', delimiter=',')
    np.savetxt("Bubblesplit.csv", Bubblesplit, fmt='%2f', delimiter=',')
    np.savetxt("Bubblecoalescence.csv", Bubblecoalescence, fmt='%2f', delimiter=',')
