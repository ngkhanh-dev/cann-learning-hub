# -*- coding: utf-8 -*-


class SisConfig:
    """ Client configuration parameters, including timeouts and proxy. """
    def __init__(self):
        self.connect_timeout = 10
        self.read_timeout = 10
        self.connect_lost_timeout = 10
        self.proxy = None
        self.certificate_check = False
        self.websocket_wait_time = 20

    def set_websocket_wait_time(self, websocket_wait_time):
        self.websocket_wait_time = websocket_wait_time

    def get_websocket_wait_time(self):
        return self.websocket_wait_time

    def set_certificate_check(self, certificate_check):
        self.certificate_check = certificate_check

    def get_certificate_check(self):
        return self.certificate_check

    def set_connect_timeout(self, timeout):
        """
            Set connection timeout.
        :param timeout: seconds
        """
        self.connect_timeout = timeout

    def get_connect_timeout(self):
        """
            Return connection timeout.
        :return: connect_timeout, in seconds
        """
        return self.connect_timeout

    def set_read_timeout(self, timeout):
        """
            Set read timeout.
        :param timeout: seconds
        """
        self.read_timeout = timeout

    def get_read_timeout(self):
        """
            Return read timeout.
        :return: read_timeout, in seconds
        """
        return self.read_timeout

    def set_proxy(self, proxy):
        """
            Set proxy.
        :param proxy: formatted as a list, [host, port] or [host, port, username, password]
        """
        self.proxy = proxy

    def get_proxy(self):
        """
            Return proxy.
        :return: proxy
        """
        return self.proxy

    def set_connect_lost_timeout(self, timeout):
        """
            Set connect lost timeout; no need to configure this parameter when concurrency requirements are met.
        :param timeout: seconds
        """
        self.connect_lost_timeout = timeout

    def get_connect_lost_timeout(self):
        """
            Return connect lost timeout.
        :return: connect_lost_timeout, in seconds
        """
        return self.connect_lost_timeout
