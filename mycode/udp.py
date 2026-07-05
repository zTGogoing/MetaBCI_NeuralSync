# -*- coding: utf-8 -*-

# 导入 socket，用于 UDP 发送
import socket

# 导入 time，用于每隔一秒发送一次
import time

# 改成另一台电脑的 IPv4 地址
TARGET_IP = "192.168.31.11"

# 改成另一台电脑监听的端口
TARGET_PORT = 53003

# 创建 UDP socket
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# 依次发送 1~7
for command in [1, 2, 3, 4, 5, 6, 7]:
    # 把数字转成字符串，再编码成 bytes
    data = str(command).encode("utf-8")

    # 发送到另一台电脑
    sock.sendto(data, (TARGET_IP, TARGET_PORT))

    print("已发送：{} -> {}:{}".format(command, TARGET_IP, TARGET_PORT))

    # 等待 1 秒
    time.sleep(1.0)

# 关闭 socket
sock.close()