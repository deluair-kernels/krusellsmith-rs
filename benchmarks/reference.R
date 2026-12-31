# Binary input matches the Rust benchmark exporter (little-endian).
args <- commandArgs(trailingOnly=TRUE)
file <- file(args[1], "rb")
doubles <- function(n) readBin(file, "double", n, size=8, endian="little")

if (args[2]=="profile") {
    A <- matrix(doubles(25), 5)
    L <- doubles(5)
    grid <- doubles(512)
    data <- doubles(319)
    # vec(A P A') = (A kron A) vec(P)
    F <- kronecker(A, A)
    V <- kronecker(t(L), diag(5))
    ii <- rep(1:5, 5)
    jj <- rep(1:5, each=5)
    kernel <- function() {
        x <- matrix(0, 5, 512)
        P <- matrix(0, 25, 512)
        ss <- ld <- numeric(512)
        r <- grid^2
        for (y in data) {
            x <- A %*% x
            P <- F %*% P
            P[25,] <- P[25,]+1
            v <- V %*% P
            s <- r+drop(crossprod(L,v))
            e <- y-drop(crossprod(L,x))
            ld <- ld+log(s)
            ss <- ss+e*e/s
            gain <- v/rep(s,each=5)
            x <- x+gain*rep(e,each=5)
            P <- P-gain[ii,]*v[jj,]
        }
        variance <- ss/length(data)
        sigma <- sqrt(variance)
        noise <- sigma*grid
        -0.5*(length(data)*(1+log(2*pi*variance))+ld)
    }
} else {
    init <- doubles(320)
    blocks <- matrix(doubles(321*20000), 321)
    # The small uint64 destination indices have zero high words.
    indices <- readBin(writeBin(as.vector(blocks[2:161,]),raw()),"integer",6400000)[seq(1,6400000,2)]
    dst <- matrix(rep(indices,each=2)+1:2,640)
    w <- matrix(blocks[162:321,],320)
    prob <- matrix(rep(blocks[1,],each=320),640)
    left <- seq(1,640,by=2)
    right <- left+1
    kernel <- function() {
        x <- init
        flows <- numeric(640)
        # Leading zeros ensure all 160 destinations occur in order.
        zero <- matrix(0,160,2)
        for (t in seq_len(10000)) {
            hi <- x*w[,t]
            flows[left] <- x-hi
            flows[right] <- hi
            p <- prob[,t]
            x <- as.vector(rowsum(rbind(zero,cbind(flows*p,flows*(1-p))),
                                   c(1:160,dst[,t]),reorder=FALSE))
        }
        x
    }
}
close(file)
for (run in 1:10) {
    start <- Sys.time()
    result <- kernel()
    ns <- round(as.numeric(difftime(Sys.time(),start,units="secs"))*1e9)
    cat(sprintf("%.0f [%s]\n",ns,paste(sprintf("%.17g",result),collapse=",")))
}
