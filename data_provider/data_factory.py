from torch.utils.data import DataLoader

# ===============================================================
# FIT datasets
# ===============================================================
from data_provider.data_loader_fit_num_meta import Dataset_DualSG_Fit_Num_Meta
from data_provider.data_loader_fit_fusion import Dataset_DualSG_Fit_Fusion

# ===============================================================
# GeoStyle datasets
# ===============================================================
from data_provider.data_loader_geo_num_meta import Dataset_DualSG_Geo_Num_Meta
from data_provider.data_loader_geo_fusion import Dataset_DualSG_Geo_Fusion


# ===============================================================
# Dataset Registry
# ===============================================================
data_dict = {
    # FIT
    'FIT_Meta': Dataset_DualSG_Fit_Num_Meta,
    'FIT_Fusion': Dataset_DualSG_Fit_Fusion,

    # GeoStyle
    'Geo_Meta': Dataset_DualSG_Geo_Num_Meta,
    'Geo_Fusion': Dataset_DualSG_Geo_Fusion,
}


# ===============================================================
# data_provider 主入口
# ===============================================================
def data_provider(args, flag):
    """
    DualSG data provider

    Parameters
    ----------
    args.data : str
        One of:
        - FIT_Meta
        - FIT_Fusion
        - Geo_Meta
        - Geo_Fusion
    flag : str
        train / val / test
    """

    assert args.data in data_dict, f"Unsupported dataset: {args.data}"

    timeenc = 0 if args.embed != 'timeF' else 1
    shuffle_flag = False if flag.lower() == 'test' else True
    drop_last = False
    batch_size = args.batch_size
    freq = args.freq

    # ===========================================================
    # FIT Fusion（数值 + 文本语义）
    # ===========================================================
    if args.data == 'FIT_Fusion':
        if not hasattr(args, "caption_emb_path"):
            raise ValueError("args.caption_emb_path must be set for FIT_Fusion")

        data_set = Dataset_DualSG_Fit_Fusion(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            scale=args.scale,
            timeenc=timeenc,
            freq=freq,
            caption_emb_path=args.caption_emb_path,
        )

    # ===========================================================
    # FIT Meta（纯数值流，含 city / gender / age / element）
    # ===========================================================
    elif args.data == 'FIT_Meta':
        data_set = Dataset_DualSG_Fit_Num_Meta(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            scale=args.scale,
            timeenc=timeenc,
            freq=freq,
        )

    # ===========================================================
    # GeoStyle Fusion（数值 + 文本语义）
    # ===========================================================
    elif args.data == 'Geo_Fusion':
        if not hasattr(args, "caption_emb_path"):
            raise ValueError("args.caption_emb_path must be set for Geo_Fusion")

        data_set = Dataset_DualSG_Geo_Fusion(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            scale=args.scale,
            timeenc=timeenc,
            freq=freq,
            caption_emb_path=args.caption_emb_path,
            use_element=getattr(args, "use_element", False),
        )

    # ===========================================================
    # GeoStyle Meta（纯数值流，默认 No Meta，可选 element）
    # ===========================================================
    elif args.data == 'Geo_Meta':
        data_set = Dataset_DualSG_Geo_Num_Meta(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            scale=args.scale,
            timeenc=timeenc,
            freq=freq,
            use_element=getattr(args, "use_element", False),
        )

    else:
        raise NotImplementedError(f"Unhandled dataset type: {args.data}")

    print(f"[{flag.upper()}] {len(data_set)} samples ({args.data})")

    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last,
    )

    return data_set, data_loader
