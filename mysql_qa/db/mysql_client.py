# -*- coding:utf-8 -*-
# 设置Python文件的编码格式为UTF-8，确保中文等特殊字符正常解析
import pymysql  # 导入pymysql库，用于实现Python与MySQL数据库的交互
# 导入pandas
import pandas as pd  # 导入pandas库并简写为pd，用于读取和处理CSV格式的数据
# 导入配置和日志
import sys, os  # 导入sys（系统参数）和os（操作系统路径/文件操作）模块



# ======================== 板块1：设置项目根目录并导入自定义模块 ========================
# 获取当前文件所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))  # os.path.abspath(__file__)获取当前文件的绝对路径；os.path.dirname()提取该路径的目录部分（去掉文件名）
# print(f'current_dir--》{current_dir}')  # 打印当前文件所在目录（调试用，注释状态）
module_dir = os.path.dirname(current_dir)  # 向上回溯一级目录，获取当前目录的上级目录路径
# print(f'module_dir--》{module_dir}')  # 打印上级目录路径（调试用，注释状态）
project_root = os.path.dirname(module_dir)  # 再次向上回溯一级目录，确定为项目根目录路径
sys.path.insert(0, project_root)  # 将项目根目录插入到Python的模块搜索路径首位，确保能导入根目录下的自定义模块
from base import Config, logger  # 从项目根目录的base模块中导入自定义的Config配置类和logger日志对象




# ======================== 板块2：定义MySQL数据库操作客户端类 ========================
class MySQLClient:  # 定义名为MySQLClient的类，封装所有MySQL数据库操作逻辑
    def __init__(self):  # 类的构造方法，实例化类时自动执行，用于初始化数据库连接等资源
        # 初始化日志
        self.logger = logger  # 将导入的logger日志对象赋值为实例属性，供类内方法调用
        try:  # 捕获数据库连接过程中的异常
            # 连接 MySQL 数据库
            self.connection = pymysql.connect(  # 调用pymysql.connect()建立数据库连接，返回的连接对象赋值为实例属性
                host=Config().MYSQL_HOST,  # 从Config类实例中获取MySQL服务器地址
                user=Config().MYSQL_USER,  # 从Config类实例中获取MySQL登录用户名
                port=3306,  # 指定MySQL服务的端口号（非默认3306，此处为3307）
                password=Config().MYSQL_PASSWORD,  # 从Config类实例中获取MySQL登录密码
                database=Config().MYSQL_DATABASE  # 从Config类实例中获取要连接的数据库名
            )
            # 创建游标
            self.cursor = self.connection.cursor()  # 通过数据库连接对象创建游标对象，用于执行SQL语句，赋值为实例属性
            # 记录连接成功
            self.logger.info("MySQL 连接成功")  # 记录INFO级别的日志，提示数据库连接成功
        except pymysql.MySQLError as e:  # 捕获pymysql库抛出的MySQL相关异常
            # 记录连接失败
            self.logger.error(f"MySQL 连接失败: {e}")  # 记录ERROR级别的日志，提示连接失败并输出异常信息
            raise  # 重新抛出异常，让调用方感知连接失败的错误


    # ======================== 子板块2.1：创建数据库表 ========================
    def create_table(self):  # 定义创建数据表的方法
        create_table_query = '''  # 定义创建表的SQL语句，使用三引号支持多行字符串
        CREATE TABLE IF NOT EXISTS jpkb (  # 若jpkb表不存在则创建，避免重复创建报错
            id INT AUTO_INCREMENT PRIMARY KEY,  # 定义id列，整型，自增，设为主键
            subject_name VARCHAR(20),  # 定义subject_name列，字符串类型，最大长度20（存储学科名称）
            question VARCHAR(1000),  # 定义question列，字符串类型，最大长度1000（存储问题）
            answer VARCHAR(1000))  # 定义answer列，字符串类型，最大长度1000（存储答案）
        '''
        try:  # 捕获创建表过程中的异常
            self.cursor.execute(create_table_query)  # 通过游标执行创建表的SQL语句
            self.connection.commit()  # 提交事务，确认表的创建操作（MySQL默认需要手动提交DML/DDL事务）
            self.logger.info("表创建成功")  # 记录INFO级日志，提示表创建成功
        except pymysql.MySQLError as e:  # 捕获MySQL相关异常
            self.logger.error(f"表创建失败: {e}")  # 记录ERROR级日志，提示创建失败并输出异常信息
            raise  # 重新抛出异常

    # ======================== 子板块2.2：从CSV文件插入数据到表中 ========================
    def insert_data(self, csv_path):  # 定义插入数据的方法，参数csv_path为CSV文件路径
        try:  # 捕获数据插入过程中的异常
            data = pd.read_csv(csv_path)  # 使用pandas的read_csv方法读取CSV文件，返回DataFrame格式的数据
            print(data.head())  # 打印DataFrame的前5行数据（调试用）
            for _, row in data.iterrows():  # 遍历DataFrame的每一行数据（_忽略行索引，row为每行数据的Series对象）
                insert_query = "INSERT INTO jpkb (subject_name, question, answer) VALUES (%s, %s, %s)"  # 定义插入数据的SQL模板（%s为参数占位符，防止SQL注入）
                self.cursor.execute(insert_query, (row["学科名称"], row["问题"],row["答案"]))  # 执行插入SQL，将每行的"学科名称""问题""答案"列值作为参数传入
            self.connection.commit()  # 提交事务，确认所有插入操作
            self.logger.info("Mysql数据插入成功")  # 记录INFO级日志，提示数据插入成功
        except Exception as e:  # 捕获所有类型的异常（包括pandas读取CSV、SQL执行等异常）
            self.logger.error(f'Mysql数据插入失败:{e}')  # 记录ERROR级日志，提示插入失败并输出异常信息
            # .rollback()取消当前事务的所有操作，让数据库"回到"执行这些操作状态之前的一个状态
            self.connection.rollback()  # 事务回滚，撤销本次所有插入操作，保证数据一致性
            raise  # 重新抛出异常

    # ======================== 子板块2.3：查询表中所有问题 ========================
    def fetch_questions(self):  # 定义查询所有问题的方法
        # 获取所有问题
        try:  # 捕获查询过程中的异常
            # 执行查询
            self.cursor.execute("SELECT question FROM jpkb")  # 执行SQL查询，获取jpkb表中所有question列的数据
            # 获取结果
            #   # results:(('static静态方法使用非静态变量',), ...)
            results = self.cursor.fetchall()  # 获取游标执行查询后的所有结果，返回格式为元组嵌套元组
            # 记录获取成功
            self.logger.info("成功获取问题")  # 记录INFO级日志，提示查询成功
            # 返回结果
            return results  # 将查询结果返回给调用方
        except pymysql.MySQLError as e:  # 捕获MySQL相关异常
            # 记录查询失败
            self.logger.error(f"查询失败: {e}")  # 记录ERROR级日志，提示查询失败并输出异常信息
            # 返回空列表
            return []  # 查询失败时返回空列表，避免调用方处理None时出错

    # ======================== 子板块2.4：根据问题查询对应答案 ========================
    def fetch_answer(self, question):  # 定义查询指定问题答案的方法，参数question为要查询的问题字符串
        # 获取指定问题的答案
        try:  # 捕获查询过程中的异常
            # 执行查询
            self.cursor.execute("SELECT answer FROM jpkb WHERE question=%s", (question,))  # 执行带参数的SQL查询，根据question匹配对应的answer
            # 获取结果
            result = self.cursor.fetchone()  # 获取查询结果的第一行（匹配的第一条数据），返回单个元组或None
            # print(f'result--》{result}')  # 打印查询结果（调试用，注释状态）
            # 返回答案或 None
            return result[0] if result else None  # 若查询到结果，返回元组第一个元素（answer值）；否则返回None
        except pymysql.MySQLError as e:  # 捕获MySQL相关异常
            # 记录答案获取失败
            self.logger.error(f"答案获取失败: {e}")  # 记录ERROR级日志，提示查询失败并输出异常信息
            # 返回 None
            return None  # 查询失败时返回None

    # ======================== 子板块2.5：关闭数据库连接 ========================
    def close(self):  # 定义关闭数据库连接的方法 防止内存泄漏
        # 关闭数据库连接
        try:  # 捕获关闭连接过程中的异常
            # 关闭连接
            self.connection.close()  # 调用连接对象的close方法，关闭数据库连接，释放资源
            # 记录关闭成功
            self.logger.info("MySQL 连接已关闭")  # 记录INFO级日志，提示连接已关闭
        except pymysql.MySQLError as e:  # 捕获MySQL相关异常
            # 记录关闭失败
            self.logger.error(f"关闭连接失败: {e}")  # 记录ERROR级日志，提示关闭失败并输出异常信息
    """
    MySQL 服务器对同时存在的连接数有严格限制（默认一般是 151 个），而 Python 程序和 MySQL 建立的connection（连接）、
    cursor（游标）都是操作系统级别的资源，这些资源不会自动释放 —— 你定义close()方法，就是主动回收这些资源。
    每次实例化MySQLClient()都会新建一个连接，如果不关闭：
    短时间内多次创建实例（比如循环 / 接口调用），会快速占满 MySQL 的最大连接数；
    其他程序 / 同事连不上 MySQL，报Too many connections错误，直接导致服务不可用。
    """
# ======================== 板块3：主程序入口（测试代码） ========================
if __name__ == '__main__':  # 判断当前脚本是否为直接运行（而非被导入），若是则执行以下测试代码
    mysql_client = MySQLClient()  # 实例化MySQLClient类，创建数据库客户端对象（自动执行__init__建立连接）
    # mysql_client.create_table()  # 调用创建表方法（测试用，注释状态）
    # mysql_client.insert_data(csv_path='../data/JP学科知识问答.csv')  # 调用插入数据方法（测试用，注释状态）
    # results = mysql_client.fetch_questions()  # 调用查询所有问题方法（测试用，注释状态）
    # print(f'results--》{results}')  # 打印所有问题查询结果（测试用，注释状态）
    a = mysql_client.fetch_answer(question="在磁盘中无法新建文本文档")  # 调用查询答案方法，传入指定问题
    print(f'a--》{a}')  # 打印查询到的答案
    mysql_client.close()  # 调用关闭连接方法，释放数据库资源