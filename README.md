import numpy as np
import matplotlib.pyplot as plt


def kiem_tra_du_lieu(x, y):
    """Kiểm tra tính hợp lệ của bộ điểm mốc đầu vào (x, y)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("Mảng x và y phải là danh sách hoặc mảng 1 chiều.")
    if len(x_arr) == 0:
        raise ValueError("Dữ liệu đầu vào không được rỗng.")
    if len(x_arr) != len(y_arr):
        raise ValueError(f"Lệch kích thước: len(x)={len(x_arr)} != len(y)={len(y_arr)}.")
    if len(np.unique(x_arr)) != len(x_arr):
        raise ValueError("Các mốc nội suy x_i phải đôi một phân biệt (tránh chia cho 0).")
    return x_arr, y_arr


def lap_bang_ty_sai_phan(x, y):
    """
    Lập bảng tỷ sai phân và trích xuất bộ hệ số đa thức nội suy Newton.
    Input : x, y - danh sách hoặc mảng tọa độ các điểm mốc
    Output: bang_tsp (ma trận n x n), he_so (mảng 1 chiều chứa a_0 ... a_{n-1})
    """
    x_arr, y_arr = kiem_tra_du_lieu(x, y)
    n = len(x_arr)

    # Khởi tạo ma trận vuông (n x n) và gán cột 0 bằng giá trị y_i
    bang_tsp = np.zeros((n, n), dtype=float)
    bang_tsp[:, 0] = y_arr

    # Tính lần lượt các cột tỷ sai phân từ cấp 1 đến cấp n - 1
    for j in range(1, n):
        for i in range(n - j):
            tu_so = bang_tsp[i + 1, j - 1] - bang_tsp[i, j - 1]
            mau_so = x_arr[i + j] - x_arr[i]
            bang_tsp[i, j] = tu_so / mau_so

    # Đường chéo trên (hàng 0) chính là bộ hệ số của đa thức Newton
    he_so = bang_tsp[0, :].copy()
    return bang_tsp, he_so


def tinh_gia_tri_newton(x, he_so, x_can_tinh):
    """
    Tính giá trị đa thức Newton P(x_can_tinh) theo lược đồ Horner mở rộng.
    Độ phức tạp tính toán: O(n).
    """
    n = len(x)
    ket_qua = he_so[n - 1]
    for k in range(n - 2, -1, -1):
        ket_qua = ket_qua * (x_can_tinh - x[k]) + he_so[k]
    return float(ket_qua)


def bieu_dien_da_thuc(x, he_so):
    """Tạo chuỗi biểu diễn tường minh của đa thức nội suy Newton."""
    thanh_phan = [f"{he_so[0]:.4g}"]
    tich_nhan_tu = ""
    for k in range(1, len(he_so)):
        dau_moc = f"(x - {x[k-1]:g})" if x[k-1] >= 0 else f"(x + {abs(x[k-1]):g})"
        tich_nhan_tu += dau_moc
        if abs(he_so[k]) > 1e-12:
            dau = "+" if he_so[k] >= 0 else "-"
            thanh_phan.append(f" {dau} {abs(he_so[k]):.4g}{tich_nhan_tu}")
    return "P(x) = " + "".join(thanh_phan)


def in_bao_cao_ket_qua(x, y, x_can_tinh):
    """In chi tiết bảng tỷ sai phân, biểu thức đa thức và giá trị nội suy."""
    bang_tsp, he_so = lap_bang_ty_sai_phan(x, y)
    gia_tri = tinh_gia_tri_newton(x, he_so, x_can_tinh)
    n = len(x)

    print("=== BẢNG TỶ SAI PHÂN ===")
    tieu_de = "   x_i   | " + " | ".join([f"  Cấp {j}   " for j in range(n)])
    print(tieu_de)
    print("-" * len(tieu_de))
    for i in range(n):
        cac_cot = [f"{bang_tsp[i, j]:10.4f}" if j < n - i else " " * 10 for j in range(n)]
        print(f"{x[i]:8.3f} | " + " | ".join(cac_cot))

    print("=== ĐA THỨC NỘI SUY NEWTON ===")
    print(bieu_dien_da_thuc(x, he_so))
    print(f"==> Giá trị nội suy tại x* = {x_can_tinh}: P({x_can_tinh}) = {gia_tri:.6f}\n")
    return bang_tsp, he_so, gia_tri


if __name__ == "__main__":
    # Kiểm nghiệm 1: Mốc không cách đều
    x1 = [1.0, 2.0, 4.0, 5.0]
    y1 = [2.0, 3.0, 23.0, 54.0]
    in_bao_cao_ket_qua(x1, y1, x_can_tinh=3.0)

    # Kiểm nghiệm 2: Xấp xỉ hàm f(x) = 2^x trên lưới mốc cách đều
    x2 = [0.0, 1.0, 2.0, 3.0]
    y2 = [1.0, 2.0, 4.0, 8.0]
    _, _, p_val = in_bao_cao_ket_qua(x2, y2, x_can_tinh=1.5)
    print(f"Sai số tuyệt đối so với 2^1.5: {abs(2**1.5 - p_val):.6f}")
