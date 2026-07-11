---
title: "06. Docker AI相关软件安装"
confluence_page_id: 184582365
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582365
version: 3
updated_at: 2026-07-10T04:34:49.262Z
---
# Docker 使用文档

## 一、Docker 概述

### 1.1 Docker 发展之路

在过去，每当业务部门想运行新的应用时，IT 部门就需要购买新的服务器来满足需求。VMware 的出现终结了这个时代，使得 IT 部门可以更高效地利用现有的和新的机器资源，产生更大的价值。但即使 VMware 和虚拟机模型这么优秀的技术，也存在其缺点。在 VMware 和 Hypervisor 成功之后，出现了更高效并且更轻量级的虚拟化技术——容器。

但容器技术在发展之初很难应用于生产环境，只在拥有 Linux 内核工程师的 Web 巨头的数据中心中才能看到实际应用。Docker 公司出现后，容器虚拟化技术开始被大众广泛使用。

### 1.2 Docker Desktop 安装

Docker Desktop 是官方推荐的桌面端 Docker 一体化解决方案，集成了 Docker Engine、Docker CLI、Docker Compose、Kubernetes 等常用组件，支持 Windows、macOS 和 Linux，适合本地开发调试使用。

#### 1.2.1 系统要求

-

**Windows**：Windows 10/11 64 位专业版、企业版或教育版（需启用 WSL 2 或 Hyper-V）


-

**macOS**：macOS 12 (Monterey) 及以上版本，支持 Intel 和 Apple Silicon 芯片


-

**Linux**：Ubuntu、Debian、Fedora 等主流发行版


-

至少 4GB 内存（推荐 8GB 及以上，运行 OpenSearch 等重型服务建议 16GB）


#### 1.2.2 下载安装

前往 Docker 官网下载对应平台的安装包：

`[https://www.docker.com/products/docker-desktop/](https://www.docker.com/products/docker-desktop/)`

**Windows 安装步骤：**

1.

下载 `Docker Desktop Installer.exe`


1.

双击运行安装程序，根据提示勾选 "Use WSL 2 instead of Hyper-V"（推荐）


1.

安装完成后重启电脑


1.

启动 Docker Desktop，等待右下角鲸鱼图标变为稳定状态


**macOS 安装步骤：**

1.

根据芯片类型下载 `Docker.dmg`（Intel 或 Apple Silicon 版本）


1.

将 Docker 图标拖入 Applications 文件夹


1.

打开 Docker Desktop，授予必要权限即可


#### 1.2.3 配置镜像加速

由于网络原因，直接从 Docker Hub 拉取镜像速度较慢，建议配置国内镜像加速。

打开 Docker Desktop → Settings → Docker Engine，在 JSON 配置中添加 `registry-mirrors`：


```text
{"builder":{"gc":{"defaultKeepStorage":"20GB","enabled":true}},"experimental":false,"registry-mirrors":["https://docker.m.daocloud.io","https://docker.1panel.live"]}
```


点击 **Apply & Restart** 使配置生效。

#### 1.2.4 资源配置

进入 Settings → Resources，根据需要调整：

-

**CPUs**：建议至少 4 核


-

**Memory**：运行 OpenSearch、PostgreSQL 等多个服务时建议至少 8GB


-

**Disk image size**：建议 60GB 及以上


#### 1.2.5 验证安装

在终端中执行：


```text
docker version
docker compose version
```


若都能正常返回版本号，说明安装成功。

### 1.3 Docker 常见操作

#### 1.3.1 查看 Docker 版本


```text
docker version
```


#### ![](https://wiki.suncaper.net/download/attachments/178557577/image2021-1-17_19-7-21.png?version=1&modificationDate=1779367909899&api=v2)

#### 1.3.2 镜像

将 Docker 镜像理解为一个包含了 OS 文件系统和应用的对象会很有帮助。虚拟机模板本质上是处于关机状态的虚拟机，而 Docker 镜像实际上等价于未运行的容器。如果你是一名开发者，可以将镜像比作类（Class）。

查看本地镜像：


```text
docker image ls
```


![](https://wiki.suncaper.net/download/attachments/178557577/image2021-1-17_19-10-6.png?version=1&modificationDate=1779367909819&api=v2)

拉取镜像：


```text
docker pull ubuntu
```


#### ![](https://wiki.suncaper.net/download/attachments/178557577/image2021-1-17_19-12-56.png?version=1&modificationDate=1779367909806&api=v2)

![](https://wiki.suncaper.net/download/attachments/178557577/image2021-1-17_19-13-39.png?version=1&modificationDate=1779367909790&api=v2)

#### 1.3.3 容器

使用镜像启动容器：


```text
docker container run -it ubuntu:latest /bin/bash
```


![](https://wiki.suncaper.net/download/attachments/184582365/image-2026-7-10_12-26-37.png?version=1&modificationDate=1783657915658&api=v2)

参数说明：

-

`docker container run`：启动一个容器


-

`-it`：以交互模式启动容器


-

`ubuntu:latest`：指定镜像名称和标签


-

`/bin/bash`：容器内运行的 Shell


进入容器后执行 `top` 可以看到容器内只有极精简的进程在运行。

![](https://wiki.suncaper.net/download/attachments/184582365/image-2026-7-10_12-27-8.png?version=1&modificationDate=1783657915644&api=v2)

连续按 `Ctrl+p`、`Ctrl+q` 可以退出容器但不结束运行。

后台启动容器：


```text
docker container run -d ubuntu:latest
```


#### 1.3.4 查看运行中的容器


```text
docker ps
```


#### ![](https://wiki.suncaper.net/download/attachments/184582365/image-2026-7-10_12-26-13.png?version=1&modificationDate=1783657915678&api=v2)

#### 1.3.5 连接到运行中的容器


```text
docker container exec -it <container_id> /bin/bash
```


#### ![](https://wiki.suncaper.net/download/attachments/184582365/image-2026-7-10_12-27-38.png?version=1&modificationDate=1783657915625&api=v2)

#### 1.3.6 停止和删除容器


```text
docker kill <container_id>
docker rm <container_id>
```


## 二、Docker 镜像

### 2.1 拉取镜像

使用 `docker pull <image>:<tag>` 拉取镜像。Docker 镜像存储在镜像仓库服务（Image Registry）中，默认使用 Docker Hub（`[https://hub.docker.com/](https://hub.docker.com/)`）。

![](https://wiki.suncaper.net/download/attachments/184582365/image-2026-7-10_12-27-58.png?version=1&modificationDate=1783657915602&api=v2)

### 2.2 镜像分层

Docker 镜像由多个只读层组成，Docker 负责堆叠这些镜像层，并将它们表示为单个统一的对象。这些分层可以被共享，若本地已存在该分层就无须重复下载。

![](https://wiki.suncaper.net/download/thumbnails/184582365/image-2026-7-10_12-28-13.png?version=1&modificationDate=1783657915578&api=v2)

![](https://wiki.suncaper.net/download/attachments/184582365/image-2026-7-10_12-28-55.png?version=1&modificationDate=1783657915541&api=v2)

### 2.3 删除镜像


```text
docker image rm <image_id>
```


## ![](https://wiki.suncaper.net/download/attachments/184582365/image-2026-7-10_12-29-12.png?version=1&modificationDate=1783657915528&api=v2)

## 三、Docker 容器

容器是镜像的运行时实例。正如从虚拟机模板启动 VM 一样，用户也可以从单个镜像启动一个或多个容器。虚拟机和容器最大的区别是容器更快、更轻量级——容器共享其所在主机的操作系统内核，而虚拟机运行在完整的操作系统之上。

![](https://wiki.suncaper.net/download/attachments/184582365/image-2026-7-10_12-29-37.png?version=1&modificationDate=1783657915514&api=v2)

![](https://wiki.suncaper.net/download/thumbnails/184582365/image-2026-7-10_12-29-49.png?version=1&modificationDate=1783657915500&api=v2)

![](https://wiki.suncaper.net/download/thumbnails/184582365/image-2026-7-10_12-30-0.png?version=1&modificationDate=1783657915472&api=v2)

### 3.1 启动容器


```text
# 交互式启动
docker run -it ubuntu /bin/bash

# 后台启动
docker run -d ubuntu

# 指定容器名称
docker run --name new -it ubuntu /bin/bash

# 停止容器
docker stop <container_id>

# 列出所有容器（包括已停止的）
docker ps -a

# 启动已停止的容器
docker start <container_id>

# 删除容器
docker rm <container_id>

# 删除所有容器
docker rm $(docker ps -aq)
```


## 四、使用 Docker Compose 编排基础环境

多数现代应用由多个更小的服务协同组成一个完整可用的系统。部署和管理繁多的服务是困难的，而这正是 Docker Compose 要解决的问题。Docker Compose 通过一个声明式的 YAML 配置文件描述整个应用，从而使用一条命令完成部署。

Docker Desktop 已内置 Docker Compose V2，无需额外安装，可直接使用 `docker compose` 命令（注意 V2 是空格分隔，不再是 V1 的 `docker-compose`）。

验证：


```text
docker compose version
```


### 4.1 目录结构

以下以搭建 **Redis + PostgreSQL + OpenSearch** 基础中间件环境为例，说明如何通过 Docker Compose 一键拉起本地开发所需的依赖服务。

建议按如下结构组织文件：

```text
infra/
├── docker-compose.yml
├── init-postgres.sql
└── opensearch/
    └── Dockerfile
```

### 4.2 OpenSearch 自定义镜像

OpenSearch 官方镜像默认不包含中文分词能力，我们基于官方镜像扩展安装 IK 中文分词插件。

在 `opensearch/Dockerfile` 中：


```text
FROM opensearchproject/opensearch:2.19.5

RUN /usr/share/opensearch/bin/opensearch-plugin install --batch \
    https://release.infinilabs.com/analysis-ik/stable/opensearch-analysis-ik-2.19.5.zip
```


该 Dockerfile 基于 `opensearchproject/opensearch:2.19.5` 官方镜像，通过 `opensearch-plugin install` 命令安装 InfiniLabs 提供的 IK 分词插件，`--batch` 参数用于跳过交互式确认。

### 4.3 PostgreSQL 初始化脚本

PostgreSQL 容器首次启动时会自动执行挂载到 `/docker-entrypoint-initdb.d/` 目录下的 SQL 脚本。可在 `init-postgres.sql` 中创建业务所需的数据库和用户，例如：


```text
-- 创建业务数据库
CREATE DATABASE app_db;

-- 创建业务用户并授权
CREATE USER app_user WITH PASSWORD 'app_pwd';
GRANT ALL PRIVILEGES ON DATABASE app_db TO app_user;
```


如果暂时不需要额外初始化，可创建一个空文件占位，或在 compose 中去掉该挂载。

### 4.4 docker-compose.yml


```text
services:
  # ==========================================
  # OpenSearch：搜索与向量存储
  # ==========================================
  opensearch:
    build:
      context: ./opensearch
      dockerfile: Dockerfile
    container_name: opensearch-node
    restart: unless-stopped
    environment:
      - cluster.name=opensearch-cluster
      - node.name=opensearch-node
      - discovery.type=single-node
      - bootstrap.memory_lock=true
      - "OPENSEARCH_JAVA_OPTS=-Xms512m -Xmx512m"
      - OPENSEARCH_INITIAL_ADMIN_PASSWORD=MyStrongPassword123!
    ulimits:
      memlock:
        soft: -1
        hard: -1
    volumes:
      - opensearch-data:/usr/share/opensearch/data
    ports:
      - "9200:9200"
      - "9600:9600"

  # ==========================================
  # PostgreSQL：关系型数据库
  # ==========================================
  postgres:
    image: postgres:16
    container_name: postgres
    restart: unless-stopped
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: postgres
    ports:
      - "5432:5432"
    volumes:
      - postgres-data:/var/lib/postgresql/data
      - ./init-postgres.sql:/docker-entrypoint-initdb.d/init.sql:ro
    healthcheck:
      test: [ "CMD-SHELL", "pg_isready -U postgres" ]
      interval: 5s
      timeout: 5s
      retries: 10

  # ==========================================
  # Redis：缓存与消息队列
  # ==========================================
  redis:
    image: redis:7-alpine
    container_name: redis
    restart: unless-stopped
    command: --requirepass redis-pwd
    ports:
      - "6379:6379"
    volumes:
      - redis-data:/data
    healthcheck:
      test: [ "CMD", "redis-cli", "-a", "redis-pwd", "ping" ]
      interval: 5s
      timeout: 5s
      retries: 10

volumes:
  opensearch-data:
  postgres-data:
  redis-data:
```


### 4.5 配置说明

**通用字段：**

-

`image` / `build`：指定使用的镜像，或指向 Dockerfile 所在目录进行本地构建


-

`container_name`：容器名称，方便通过名称访问


-

`restart: unless-stopped`：容器异常退出时自动重启


-

`environment`：容器内的环境变量


-

`ports`：端口映射，格式为 `宿主机端口:容器端口`


-

`volumes`：数据卷挂载，用于持久化数据


-

`healthcheck`：健康检查，供其他依赖服务判断本服务是否就绪


**OpenSearch 关键配置：**

-

`discovery.type=single-node`：单节点模式，适用于开发环境


-

`bootstrap.memory_lock=true` 配合 `ulimits.memlock`：锁定 JVM 内存，避免被交换到磁盘


-

`OPENSEARCH_JAVA_OPTS`：JVM 堆内存配置，可根据本机资源调整


-

`OPENSEARCH_INITIAL_ADMIN_PASSWORD`：初始管理员密码，OpenSearch 2.12+ 强制要求


**PostgreSQL 关键配置：**

-

通过 `POSTGRES_USER`、`POSTGRES_PASSWORD`、`POSTGRES_DB` 设置超级用户与默认库


-

将本地 `init-postgres.sql` 挂载到 `/docker-entrypoint-initdb.d/`，容器首次启动时自动执行


**Redis 关键配置：**

-

`command: --requirepass redis-pwd`：启用密码认证


-

使用 `redis:7-alpine` 精简镜像，体积小、启动快


### 4.6 常用命令

在 `docker-compose.yml` 所在目录执行：


```text
# 构建镜像（如 OpenSearch 自定义镜像）
docker compose build

# 后台启动所有服务
docker compose up -d

# 查看服务状态
docker compose ps

# 查看日志（实时）
docker compose logs -f

# 查看某个服务的日志
docker compose logs -f opensearch

# 停止所有服务
docker compose stop

# 停止并移除容器（保留 volume）
docker compose down

# 停止并移除容器及数据卷（慎用，会清空数据）
docker compose down -v

# 重启某个服务
docker compose restart redis
```


### 4.7 连接测试

服务启动完成后，可通过以下方式验证：


```text
OpenSearch：

curl -k -u admin:MyStrongPassword123! https://localhost:9200

PostgreSQL：

docker exec -it postgres psql -U postgres -c "\l"

Redis：

docker exec -it redis redis-cli -a redis-pwd ping
```


```text
若三者均能正常响应，说明基础环境已就绪，可以开始接入业务应用进行开发调试。
```

### 4.8 Docker Desktop 可视化管理

除了命令行，还可以直接在 Docker Desktop 图形界面中查看和管理这些容器：

-

**Containers** 面板：查看容器运行状态、CPU/内存占用，一键启停、进入终端、查看日志


-

**Images** 面板：管理本地镜像


-

**Volumes** 面板：查看和清理数据卷


对于本地开发而言，命令行与图形界面结合使用效率最高。
