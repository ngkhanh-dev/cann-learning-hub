# -*- coding: utf-8 -*-

import websocket
from huaweicloud_sis.utils.logger_utils import logger
from huaweicloud_sis.auth import token_service
from huaweicloud_sis.exception.exceptions import ClientException, ServerException
from huaweicloud_sis.bean.callback import RasrCallBack
from huaweicloud_sis.bean.sis_config import SisConfig
import ssl
from huaweicloud_sis.bean.rasr_request import RasrRequest
from huaweicloud_sis.bean.asr_request import SasrWebsocketRequest
from huaweicloud_sis.auth import aksk_service
import json
import time
import threading
from huaweicloud_sis.bean.sis_enum import WebsocketStatus

user_dict = dict()
time_dict = dict()

connect_sleep_time = 0.01
websocket_wait_time = 18


class RasrClient:
    """ Real-time Automatic Speech Recognition (RASR) client """

    def __init__(self, user_name=None, password=None, domain_name=None, region=None, project_id=None, callback=None,
                 config=SisConfig(), service_endpoint=None, token_url=None, retry_sleep_time=1,
                 ak=None, sk=None, use_aksk=False):
        """
            Initialize the real-time speech recognition client. AK/SK authentication is recommended.
        :param user_name:           Username; effective when use_aksk is False.
        :param password:            Password; effective when use_aksk is False.
        :param domain_name:         Account name (usually identical to username); effective when use_aksk is False.
        :param region:              Region, e.g., cn-north-4
        :param project_id:          Project ID; see https://support.huaweicloud.com/api-sis/sis_03_0008.html
        :param callback:            Callback class RasrCallBack for listening to WebSocket connection, response, disconnection, and error events
        :param service_endpoint:    Service endpoint; default is typically sufficient
        :param token_url:           Token request URL; default is typically sufficient
        :param retry_sleep_time:    Retry interval in seconds when WebSocket connection fails; defaults to 1s
        :param ak                   Access Key (AK); effective when use_aksk is True.
        :param sk                   Secret Key (SK); effective when use_aksk is True.
        :param use_aksk             Whether to use AK/SK authentication (True for AK/SK authentication, False for token authentication).
        """
        if service_endpoint is None:
            self._service_endpoint = 'wss://sis-ext.' + region + '.myhuaweicloud.com'
        else:
            self._service_endpoint = service_endpoint
        if not isinstance(callback, RasrCallBack):
            logger.error('The parameter callback must be RasrCallBack class')
            raise ClientException('The parameter callback must be RasrCallBack class')
        if not isinstance(config, SisConfig):
            logger.error('The parameter config must by SisConfig class')
            raise ClientException('The parameter config must by SisConfig class')

        self._region = region
        self._project_id = project_id
        self._config = config
        self._callback = callback
        self._status = WebsocketStatus.STATE_INIT
        self._request = None
        self._retry_sleep_time = retry_sleep_time
        self._use_aksk = use_aksk
        self._thread = None
        self._ws = None
        if use_aksk:
            if ak is None or sk is None:
                logger.error('you choose aksk authentication, ak or sk is empty, please fill in it')
                raise ClientException('ak or sk is empty, please fill in it')
            self._ak = ak
            self._sk = sk
        else:
            if user_name is None or password is None or domain_name is None:
                logger.error('you choose token authentication, username or password or domain name is empty, '
                             'please fill in it')
                raise ClientException('username or password or domain name is empty, please fill in it')
            self._token = self._get_token(user_name, password, domain_name, token_url)

        # Under normal circumstances this variable should always be False, unless the websocket-client dependency changes and stops automatically adding the host header.
        # 1. The websocket library automatically adds host info to request headers, and its header format is a list/tuple of strings, e.g. ['key1:val1', 'key2:val2'].
        # 2. APIG-signed headers also include a host field.
        # 3. Placing APIG-signed headers directly into a websocket request results in two non-overwritable host headers, causing APIG authentication to fail with HTTP 401.
        # 4. Setting this to False strips the host field from APIG-signed headers so the final request contains only one host header and passes authentication.
        self._show_host_header = False

    def _connect(self, url, headers=None):
        def _on_open(ws):
            logger.info('websocket open')
            self._status = WebsocketStatus.STATE_CONNECTED
            self._callback.on_open()

        def _on_message(ws, message):
            result = json.loads(message)
            result_type = result['resp_type']
            trace_id = result['trace_id']
            if result_type == 'START':
                self._status = WebsocketStatus.STATE_START
                self._callback.on_start('trace id is %s' % trace_id)
            elif result_type == 'EVENT':
                event = result['event']
                if event is None or event == '':
                    logger.error("empty event is invalid")
                    return
                self._callback.on_event(event)
            elif result_type == 'RESULT':
                self._callback.on_response(result)
            elif result_type == 'END':
                self._status = WebsocketStatus.STATE_END
                self._callback.on_end('trace id is %s' % trace_id)
            elif result_type == 'ERROR' or result_type == 'FATAL_ERROR':
                logger.error("now status is %s receive error resp %s" % (self._status, message))
                self._status = WebsocketStatus.STATE_ERROR
                self._callback.on_error(message)
            else:
                logger.error('%s don\'t belong to any type' % result_type)
                self._status = WebsocketStatus.STATE_ERROR

        def _on_close(ws, close_status_code='1000', close_msg='close'):
            logger.info('websocket close')
            self._status = WebsocketStatus.STATE_CLOSE
            self._callback.on_close()

        def _on_error(ws, error):
            logger.error('now status is %s, error is %s' % (self._status, error))
            self._status = WebsocketStatus.STATE_ERROR
            self._callback.on_error(error)

        if not self._check_connect():
            logger.warning("status %s can't connect,it will not execute connect" % self._status)
            return
        if self._config.get_certificate_check():
            sslopt = None
        else:
            sslopt = {"cert_reqs": ssl.CERT_NONE}
        headers = self._get_headers(url, headers)
        retry_count = 3
        self._status = WebsocketStatus.STATE_CONNECT_WAITING
        for i in range(retry_count):
            self._ws = websocket.WebSocketApp(url, headers, on_open=_on_open, on_close=_on_close,
                                              on_message=_on_message, on_error=_on_error)

            self._thread = threading.Thread(target=self._ws.run_forever,
                                            args=(None, sslopt, self._config.get_connect_lost_timeout() + 10,
                                                  self._config.get_connect_lost_timeout()))
            self._thread.daemon = True
            self._thread.start()

            try:
                status_set = {WebsocketStatus.STATE_CONNECTED, WebsocketStatus.STATE_CLOSE, WebsocketStatus.STATE_ERROR}
                self._wait_status(status_set, self._config.get_connect_timeout())
                break
            except Exception as e:
                logger.warning("connect occurs exception %s" % str(e))
        if self._status != WebsocketStatus.STATE_CONNECTED:
            error_msg = 'websocket connect failed, url is %s, status is %s' % (url, self._status)
            logger.error(error_msg)
            raise ClientException(error_msg)

    def sentence_stream_connect(self, request, headers=None):
        """
            Real-time ASR single-sentence mode
        :param request: Real-time ASR request
        :return: -
        """
        self._check_request(request)
        self._request = request
        url = self._service_endpoint + '/v1/' + self._project_id + '/rasr/sentence-stream'
        self._connect(url, headers)

    def sasr_stream_connect(self, request, headers=None):
        self._check_sasr_request(request)
        self._request = request
        url = self._service_endpoint + '/v1/' + self._project_id + '/asr/short-audio'
        self._connect(url, headers)

    def continue_stream_connect(self, request, headers=None):
        """
            Real-time ASR continuous mode
        :param request: Real-time ASR request
        :return: -
        """
        self._check_request(request)
        self._request = request
        url = self._service_endpoint + '/v1/' + self._project_id + '/rasr/continue-stream'
        self._connect(url,headers)

    def short_stream_connect(self, request, headers=None):
        """
            Streaming short-sentence mode
        :param request: Real-time ASR request
        :return: -
        """
        self._check_request(request)
        self._request = request
        url = self._service_endpoint + '/v1/' + self._project_id + '/rasr/short-stream'
        self._connect(url, headers)

    def send_start(self):
        """ Send the START request to deliver configuration parameters to the server; this must be called before sending audio. """
        if not self._check_start():
            return
        message = json.dumps(self._request.construct_params())
        self._status = WebsocketStatus.STATE_START_WAITING
        self._ws.send(message, opcode=websocket.ABNF.OPCODE_TEXT)
        wait_set = {WebsocketStatus.STATE_START, WebsocketStatus.STATE_CLOSE, WebsocketStatus.STATE_ERROR}
        self._wait_status(wait_set, websocket_wait_time)

    def send_audio(self, data, byte_len=4000, sleep_time=0.06):
        """
            Send audio in chunks; byte_len specifies chunk size and sleep_time specifies the sleep interval between chunks.
        :param data:        Audio data to send
        :param byte_len:    Chunk size; recommended [2000, 20000], neither too small nor too large
        :param sleep_time:  Sleep duration after sending each chunk.
        :return: -
        """
        if not self._check_binary():
            return
        now_index = 0
        while now_index < len(data):
            next_index = now_index + byte_len
            if next_index > len(data):
                next_index = len(data)
            send_array = data[now_index: next_index]
            self._ws.send(send_array, opcode=websocket.ABNF.OPCODE_BINARY)
            now_index += byte_len
            time.sleep(sleep_time)

    def send_end(self):
        """ Send the END request to notify the server that no further audio will be transmitted. """
        if not self._check_end():
            return
        message = '{"command": "END", "cancel": "false"}'
        self._status = WebsocketStatus.STATE_END_WAITING
        self._ws.send(message, opcode=websocket.ABNF.OPCODE_TEXT)
        wait_set = {WebsocketStatus.STATE_END, WebsocketStatus.STATE_CLOSE, WebsocketStatus.STATE_ERROR}
        self._wait_status(wait_set, websocket_wait_time)

    def close(self):
        """ Must be called after sending the END request; otherwise the server automatically disconnects after 20s of inactivity and raises an exception. """
        self._status = WebsocketStatus.STATE_CLOSE
        if self._thread and self._thread.is_alive():
            self._ws.keep_running = False
            self._thread.join()
        if self._ws is not None:
            self._ws.close()

    def _check_start(self):
        if self._status == WebsocketStatus.STATE_CONNECTED or self._status == WebsocketStatus.STATE_END:
            return True
        error_msg = "status %s can't send start" % self._status
        logger.error(error_msg)
        raise ClientException(error_msg)

    def _check_binary(self):
        if self._status == WebsocketStatus.STATE_START:
            return True
        if self._status == WebsocketStatus.STATE_END:
            logger.warning("status %s can't send binary data" % self._status)
            return False
        error_msg = "status %s can't send binary data" % self._status
        logger.error(error_msg)
        raise ClientException(error_msg)

    def _check_end(self):
        if self._status == WebsocketStatus.STATE_START:
            return True
        if self._status == WebsocketStatus.STATE_END:
            logger.warning("status %s can't send end" % self._status)
            return False
        error_msg = "status %s can't send end" % self._status
        logger.error(error_msg)
        raise ClientException(error_msg)

    def _check_connect(self):
        if self._status == WebsocketStatus.STATE_ERROR:
            self.close()
            return True
        if self._status == WebsocketStatus.STATE_INIT or self._status == WebsocketStatus.STATE_CLOSE:
            return True
        logger.warning("status %s can't connect" % self._status)
        return False

    def _wait_status(self, target_status_set, max_wait_time, sleep_time=0.01):
        wait_count = int(max_wait_time / sleep_time)
        for i in range(wait_count):
            if self._status in target_status_set:
                return
            time.sleep(sleep_time)
        error_msg = "status %s is not received %s in %s time" % (self._status, target_status_set, max_wait_time)
        logger.error(error_msg)
        raise ClientException(error_msg)

    def _set_host_header(self, show_host_header):
        """
            Never call this interface when connectivity works normally. It is masked by default unless the websocket-client dependency changes and stops automatically adding the host header.
        :return:
        """
        self._show_host_header = show_host_header

    @staticmethod
    def _check_request(request):
        if not isinstance(request, RasrRequest):
            error_msg = 'The parameter of request in RasrClient should be RasrRequest class'
            logger.error(error_msg)
            raise ClientException(error_msg)

    @staticmethod
    def _check_sasr_request(request):
        if not isinstance(request, SasrWebsocketRequest):
            error_msg = 'The parameter of request  should be SasrWebsocketRequest class'
            logger.error(error_msg)
            raise ClientException(error_msg)

    def _get_headers(self, url, origin_headers):
        if self._use_aksk:
            if not url.startswith('ws'):
                logger.error('%s is invalid' % url)
                raise ClientException('%s is invalid' % url)
            new_url = 'http' + url[2:]
            headers = aksk_service.get_signed_headers(self._ak, self._sk, new_url, None, None, 'GET')
            if 'host' in headers and not self._show_host_header:
                del headers['host']
        else:
            headers = {'X-Auth-Token': self._token}
        if origin_headers is not None:
            for key in origin_headers:
                headers[key] = origin_headers[key]
        return headers

    def _get_token(self, user_name, password, domain_name, token_url):
        if self._use_aksk:
            return None
        if token_url is None:
            token_url = 'https://iam.' + self._region + '.myhuaweicloud.com/v3/auth/tokens'
        # Token caching must be handled inside the client to take effect across multiple threads.
        now_time = time.time()
        token = None
        if user_name in user_dict and user_name in time_dict:
            temp_token = user_dict[user_name]
            save_time = time_dict[user_name]
            if now_time - save_time < 5 * 3600:
                logger.info('use token cache')
                token = temp_token
        if token is None:
            token = token_service.get_token(user_name, password, domain_name, self._region,
                                            url=token_url, config=self._config)
            user_dict[user_name] = token
            time_dict[user_name] = now_time
        return token
