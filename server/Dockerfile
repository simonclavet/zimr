# The discovery server of Outfirst Trails, for Render's free plan: one program that needs nothing around it.
# Made from tools/signal_server.zig, for x86_64-linux-musl. Render tells it the port in PORT.
FROM scratch
COPY signal_server /signal_server
EXPOSE 10000
CMD ["/signal_server"]
