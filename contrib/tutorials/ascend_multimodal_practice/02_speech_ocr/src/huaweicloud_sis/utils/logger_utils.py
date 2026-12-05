# -*- coding: utf-8 -*-

import logging.handlers

# Obtain a logger instance
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] - [%(levelname)s] - [%(message)s]'
)
# Configure handler
file_handler = logging.handlers.RotatingFileHandler('huaweicloud_sis.log', maxBytes=1024*1024,
                                                    backupCount=5, encoding='utf-8')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(logging.Formatter('[%(asctime)s] - [%(levelname)s] - [%(message)s]'))

# Add file_handler
logger = logging.getLogger('huaweicloud_sis')
logger.addHandler(file_handler)
