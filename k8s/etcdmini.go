package main

import (
	"log"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"go.etcd.io/etcd/server/v3/embed"
)

func main() {
	a := map[string]string{"data-dir": "etcd-data", "listen-client-urls": "http://127.0.0.1:22379", "listen-peer-urls": "http://127.0.0.1:22380"}
	for _, x := range os.Args[1:] {
		if x == "--help" || x == "-h" {
			println("usage: etcd --data-dir --listen-client-urls --listen-peer-urls --advertise-client-urls --unsafe-no-fsync")
			return
		}
		k, v, _ := strings.Cut(strings.TrimLeft(x, "-"), "=")
		a[k] = v
	}
	c := embed.NewConfig()
	c.Dir, c.UnsafeNoFsync, c.LogLevel = a["data-dir"], true, "info"
	u, _ := url.Parse(a["listen-client-urls"])
	p, _ := url.Parse(a["listen-peer-urls"])
	c.ListenClientUrls, c.AdvertiseClientUrls = []url.URL{*u}, []url.URL{*u}
	c.ListenPeerUrls, c.AdvertisePeerUrls = []url.URL{*p}, []url.URL{*p}
	c.InitialCluster = c.InitialClusterFromName(c.Name)
	e, err := embed.StartEtcd(c)
	if err != nil {
		log.Fatal(err)
	}
	s := make(chan os.Signal, 1)
	signal.Notify(s, syscall.SIGTERM, syscall.SIGINT)
	<-s
	e.Close()
}
