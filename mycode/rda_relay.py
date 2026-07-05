# -*- coding: utf-8 -*-
"""Relay one BrainVision RDA stream to multiple local clients.

Use this when the original RDA source should only be connected once, but you
want bp_rda_recorder.py and an online demo to run at the same time.

Example
-------
Source RDA: 127.0.0.1:51244
Relay port: 127.0.0.1:51245

python MetaBCI/mycode/rda_relay.py --source-port 51244 --listen-port 51245

Then connect other MetaBCI scripts to 51245.
"""

import argparse
import socket
import struct
import threading
import time


RDA_GUID = bytes.fromhex("8e45584396c9864caf4a98bbf6c91450")
RDA_START = 1


def recv_exact(sock, n_bytes):
    chunks = []
    total = 0
    while total < n_bytes:
        chunk = sock.recv(n_bytes - total)
        if not chunk:
            raise ConnectionError("socket closed")
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def recv_rda_message(sock):
    header = recv_exact(sock, 24)
    if header[:16] != RDA_GUID:
        raise ValueError("invalid RDA message GUID")
    msg_size, msg_type = struct.unpack("<II", header[16:24])
    payload = recv_exact(sock, msg_size - 24)
    return msg_type, header + payload


class RDARelay:
    def __init__(self, args):
        self.args = args
        self.clients = []
        self.clients_lock = threading.Lock()
        self.latest_start_message = None
        self.stop_event = threading.Event()
        self.message_count = 0
        self.client_count = 0
        self.last_status = time.perf_counter()

    def run(self):
        accept_thread = threading.Thread(target=self.accept_clients, daemon=True)
        accept_thread.start()

        print(
            "Connecting upstream RDA {}:{} ...".format(
                self.args.source_host,
                self.args.source_port,
            )
        )
        with socket.create_connection(
            (self.args.source_host, self.args.source_port),
            timeout=self.args.timeout,
        ) as upstream:
            upstream.settimeout(self.args.timeout)
            print(
                "Relaying {}:{} -> {}:{} . Press Ctrl+C to stop.".format(
                    self.args.source_host,
                    self.args.source_port,
                    self.args.listen_host,
                    self.args.listen_port,
                )
            )
            try:
                while not self.stop_event.is_set():
                    msg_type, message = recv_rda_message(upstream)
                    if msg_type == RDA_START:
                        self.latest_start_message = message
                    self.broadcast(message)
                    self.message_count += 1
                    self.print_status()
            except KeyboardInterrupt:
                print("Stopping RDA relay.")
            except (TimeoutError, socket.timeout, ConnectionError, OSError) as exc:
                print(
                    "Upstream RDA stream stopped or timed out: {}: {}".format(
                        type(exc).__name__,
                        exc,
                    )
                )
            finally:
                self.stop_event.set()
                self.close_all_clients()

    def accept_clients(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.args.listen_host, self.args.listen_port))
        server.listen(8)
        server.settimeout(0.5)
        print(
            "RDA relay listening on {}:{} ...".format(
                self.args.listen_host,
                self.args.listen_port,
            )
        )

        try:
            while not self.stop_event.is_set():
                try:
                    client, addr = server.accept()
                except socket.timeout:
                    continue

                client.settimeout(self.args.timeout)
                if self.latest_start_message is not None:
                    try:
                        client.sendall(self.latest_start_message)
                    except OSError:
                        client.close()
                        continue

                with self.clients_lock:
                    self.clients.append((client, addr))
                    self.client_count += 1
                print("Client connected to relay: {}:{}".format(addr[0], addr[1]))
        finally:
            server.close()

    def broadcast(self, message):
        dead = []
        with self.clients_lock:
            for client, addr in self.clients:
                try:
                    client.sendall(message)
                except OSError:
                    dead.append((client, addr))

            if dead:
                for item in dead:
                    self.clients.remove(item)
                    item[0].close()
                    print("Client disconnected from relay: {}:{}".format(item[1][0], item[1][1]))

    def close_all_clients(self):
        with self.clients_lock:
            for client, _ in self.clients:
                try:
                    client.close()
                except OSError:
                    pass
            self.clients = []

    def print_status(self):
        now = time.perf_counter()
        if now - self.last_status < self.args.status_interval:
            return
        self.last_status = now
        with self.clients_lock:
            active_clients = len(self.clients)
        print(
            "relay messages={} active_clients={} total_clients={}".format(
                self.message_count,
                active_clients,
                self.client_count,
            )
        )


def make_parser():
    parser = argparse.ArgumentParser(
        description="Relay one BrainVision RDA stream to multiple local clients."
    )
    parser.add_argument("--source-host", default="127.0.0.1")
    parser.add_argument("--source-port", type=int, default=51244)
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=51245)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--status-interval", type=float, default=2.0)
    return parser


if __name__ == "__main__":
    RDARelay(make_parser().parse_args()).run()
